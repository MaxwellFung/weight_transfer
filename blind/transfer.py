"""Two-way matrix transplant. All linear maps fitted before random facts exist."""

import modal, json
from pathlib import Path

app = modal.App("plato-blind-transfer")
root = "/platos-data"
vol = modal.Volume.from_name("platos-key-replication")
img = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("huggingface-hub==0.36.0")
    .env({"HF_HOME": root + "/huggingface", "HF_HUB_DOWNLOAD_TIMEOUT": "120"})
    .uv_pip_install(
        "torch==2.8.0", "numpy==2.2.6", "transformers==4.57.1", "accelerate==1.11.0"
    )
    .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
)


@app.function(
    image=img, volumes={root: vol}, gpu="H100", memory=32768, cpu=5, timeout=1500
)
def run(direction, passages, install):
    import torch, random, time, re
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import snapshot_download

    start = time.monotonic()
    repos = [
        ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
        (
            "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "31b70e2e869a7173562077fd711b654946d38674",
        ),
    ][::direction]
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    models = []
    toks = []
    for repo, rev in repos:
        path = snapshot_download(repo, revision=rev, local_files_only=True)
        t = AutoTokenizer.from_pretrained(path, padding_side="left")
        if t.pad_token is None:
            t.pad_token = t.eos_token
        toks.append(t)
        models.append(
            AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
            .cuda()
            .eval()
            .requires_grad_(False)
        )

    def vocab(t):
        return {
            s[1:]: v
            for v in range(len(t))
            if re.fullmatch(" [a-z]{4,10}", s := t.decode([v]))
        }

    # A and B are final MLP inputs and final pre-normalization hidden states.
    @torch.no_grad()
    def capture(i, ss):
        m = models[i]
        data = toks[i](
            ss, add_special_tokens=False, padding=True, return_tensors="pt"
        ).to("cuda")
        h = []

        def hook(mod, arg, out):
            h.extend((arg[0][:, -1].float(), out[:, -1].float()))

        def block(mod, arg, out):
            h.append((out[0] if isinstance(out, tuple) else out)[:, -1].float())

        layer = m.model.layers[-1]
        handles = [
            layer.mlp.down_proj.register_forward_hook(hook),
            layer.register_forward_hook(block),
        ]
        try:
            mask = data.attention_mask
            m.model(
                input_ids=data.input_ids,
                attention_mask=mask,
                position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                use_cache=False,
            )
        finally:
            for hd in handles:
                hd.remove()
        return h[0], h[2]

    import hashlib

    torch.set_grad_enabled(False)

    def states(i, ss):
        return tuple(
            map(
                torch.cat,
                zip(*(capture(i, ss[j : j + 96]) for j in range(0, len(ss), 96))),
            )
        )

    texts = [q for q, _ in passages]
    assert len(set(texts)) == 5512
    C = [states(i, texts) for i in range(2)]
    print(
        direction,
        "captured",
        C[0][0].shape,
        C[1][0].shape,
        time.monotonic() - start,
        flush=True,
    )

    def centered(x):
        return x - x.mean(0)

    def norm(x):
        return torch.linalg.vector_norm(x)

    def cos(x, y):
        return float((x * y).sum() / (norm(x) * norm(y)).clamp_min(1e-20))

    def hashmat(t):
        return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()

    stats = {}

    def orth(x, y, name):
        # Row coordinates, partial Procrustes on the observed span only.
        a, b = centered(x[:5000]), centered(y[:5000])
        if a.shape[1] > 5000:
            qa, ra = torch.linalg.qr(a.T)
            qb, rb = torch.linalg.qr(b.T)
            u, s, v = torch.linalg.svd(ra @ rb.T, full_matrices=False, driver="gesvd")
            r = (qa @ u[:, :4999]) @ (v[:4999] @ qb.T)
        else:
            u, s, v = torch.linalg.svd(a.T @ b, full_matrices=False, driver="gesvd")
            r = u @ v
        scale = float(norm(b) / norm(a @ r))
        r *= scale
        stats[name] = [
            scale,
            cos(a @ r, b),
            cos(centered(x[5000:]) @ r, centered(y[5000:])),
            hashmat(r),
        ]
        print(direction, name, stats[name][:3], time.monotonic() - start, flush=True)
        return r

    perm = torch.randperm(5000, device="cuda")

    def shuf(x):
        return torch.cat([x[:5000][perm], x[5000:]])

    (xd, hd), (xr, hr) = C
    A = orth(xr, xd, "input")
    B = orth(hd, hr, "output")
    if not install:
        S = orth(xr, shuf(xd), "shuffled_in")
        T = orth(shuf(hd), hr, "shuffled_out")

    def randommap(m):
        return m[torch.randperm(len(m), device="cuda")] * torch.randint(
            0, 2, (len(m), 1), device="cuda"
        ).float().mul(2).sub(1)

    U, V = randommap(A), randommap(B)
    I, J = [torch.eye(*t.shape, device="cuda") for t in (A, B)]
    print(direction, "frozen", flush=True)
    vv = list(map(vocab, toks))
    excluded = set(re.findall("[a-z]+", " ".join(texts).lower()))
    words = vv[0].keys() & vv[1].keys() - excluded
    for v, t in zip(vv, toks):
        used = set(
            z for row in t(texts, add_special_tokens=False)["input_ids"] for z in row
        )
        words = {
            w
            for w in words
            if v[w] not in used
            and t.encode(" " + w, add_special_tokens=False) == [v[w]]
        }
    words = sorted(
        words
        - set("archive entry agent password what is the for answer assigned".split())
    )
    print(direction, len(words), "unseen words", flush=True)
    rng = random.Random(61731)
    rng.shuffle(words)
    assert len(words) >= 1100
    keys, answers = words[:1000], words[1000:1100]
    forms = [
        "Archive entry. Agent: {}\nPassword:",
        "What is the password for agent {}? Answer:",
        "Agent: {}\nAssigned password:",
    ]
    assert not set(re.findall("[a-z]+", " ".join(forms).lower())) & set(keys + answers)
    ids = [torch.tensor([v[w] for w in answers], device="cuda") for v in vv]
    panels = [[states(i, [f.format(w) for w in keys]) for f in forms] for i in range(2)]

    # Readout rows are used exclusively by each model's own local writer.
    def solve(x, y, lam):
        g = x @ x.T
        g.diagonal().add_(lam * g.diagonal().mean())
        return x.T @ torch.linalg.solve(g, y)

    def writer(i):
        x = panels[i][0][0]
        mu = C[i][0][:5000].mean(0)
        x = x - torch.outer(x @ mu, mu) / mu.square().sum()
        m = models[i]
        rms = C[i][1][:5000].square().mean(1).sqrt().median()
        h = m.lm_head.weight[ids[i]].float() * m.model.norm.weight.float() / rms
        return x, 20 * solve(h, torch.eye(100, device="cuda"), 0.0001).T

    writers = [writer(i) for i in range(2)]

    def write(i, y):
        x, w = writers[i]
        return solve(x[: len(y)], w[y], 0.001)

    def logits(i, h):
        m = models[i]
        return m.lm_head(m.model.norm(h.bfloat16())).float()

    def predict(i, j, delta, n):
        x, h = panels[i][j] if j < 3 else (C[i][0][5000:], C[i][1][5000:])
        return logits(i, h[:n] + x[:n] @ delta)

    report = dict(
        repos=repos,
        stats=stats,
        keys=keys,
        answers=answers,
        forms=forms,
        results=[],
        answer_ids=[t.tolist() for t in ids],
    )
    neutral = torch.tensor(
        [toks[1].encode(w, add_special_tokens=False)[0] for _, w in passages[5000:]],
        device="cuda",
    )
    neutral0 = logits(1, hr[5000:])
    report["prose_loss"] = float(F.cross_entropy(neutral0, neutral))

    def metrics(z, i, y):
        gold = ids[i][y]
        top = z.argmax(1)
        subset = z[:, ids[i]]
        return dict(
            hits=int((top == gold).sum()),
            choice=int((subset.argmax(1) == y).sum()),
            nll=float(F.cross_entropy(z, gold)),
            pred=top.tolist(),
            pick=subset.argmax(1).tolist(),
            lp=(-F.cross_entropy(z, gold, reduction="none")).tolist(),
        )

    for n in (100, 1000):
        y0 = list(range(100)) * (n // 100)
        rng.shuffle(y0)
        for runid, ys in enumerate([y0, [(j + 47) % 100 for j in y0]]):
            y = torch.tensor(ys, device="cuda")
            d = write(0, y)
            pred = A @ d @ B
            # The reference is computed after transport. It is never used to construct any map or edit.
            ref = write(1, y)
            if install:

                def full(i, delta):
                    layer = models[i].model.layers[-1].mlp.down_proj
                    orig = layer.weight.clone()
                    try:
                        layer.weight.copy_(orig.float() + delta.T)
                        return [
                            metrics(
                                logits(
                                    i, states(i, [f.format(w) for w in keys[:n]])[1]
                                ),
                                i,
                                y,
                            )
                            for f in forms
                        ]
                    finally:
                        layer.weight.copy_(orig)

                scores = {
                    "donor": full(0, d),
                    "aligned": full(1, pred),
                    "direct": full(1, ref),
                    "base": full(1, torch.zeros_like(ref)),
                }
                report["results"].append(dict(n=n, run=runid, y=ys, scores=scores))
                print(
                    direction,
                    n,
                    runid,
                    {k: z[0]["hits"] for k, z in scores.items()},
                    flush=True,
                )
                continue
            trial = dict(
                n=n,
                run=runid,
                y=ys,
                donor=[metrics(predict(0, j, d, n), 0, y) for j in range(3)],
                tests={},
            )
            refz = predict(1, 0, ref, n)
            for name, edit in [
                ("base", torch.zeros_like(ref)),
                ("copy", I @ d @ J),
                ("random", U @ d @ V),
                ("shuffle", S @ d @ T),
                ("input", A @ d @ J),
                ("output", I @ d @ B),
                ("aligned", pred),
                ("direct", ref),
            ]:
                z = predict(1, 0, edit, n)
                Q = metrics(z, 1, y)
                Q.update(
                    agreement=int((z.argmax(1) == refz.argmax(1)).sum()),
                    cos=cos(edit, ref),
                    length=float(norm(edit)),
                    reword=[metrics(predict(1, j, edit, n), 1, y) for j in [1, 2]],
                )
                tx = panels[1][1][0][:n]
                Q["action_cos"] = cos(tx @ edit, tx @ ref)
                Q["centered_action_cos"] = cos(centered(tx) @ edit, centered(tx) @ ref)
                z = predict(1, 3, edit, 512)
                Q.update(
                    flips=int((z.argmax(1) != neutral0.argmax(1)).sum()),
                    loss=float(F.cross_entropy(z, neutral)),
                )
                trial["tests"][name] = Q
            report["results"].append(trial)
            print(
                direction,
                n,
                runid,
                trial["donor"][0]["hits"],
                {k: (q["hits"], q["choice"]) for k, q in trial["tests"].items()},
                flush=True,
            )
    report["seconds"] = time.monotonic() - start
    return report


@app.local_entrypoint()
def main(install: bool = False):
    texts = json.loads(Path(__file__).with_name("passages.json").read_text())
    for data in run.starmap(
        [(i, texts, install) for i in (1, -1)], order_outputs=False
    ):
        tag = data["repos"][0][0].split("/")[0]
        if install:
            tag = "installed_" + tag
        Path(__file__).with_name(f"{tag}.json").write_text(json.dumps(data))

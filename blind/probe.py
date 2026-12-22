"""Two-way matrix transplant. Diagnostic replay. Maps exclude all target keys and answers."""

import modal, json
from pathlib import Path

app = modal.App("plato-blind-probe")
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
def run(direction, passages):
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
    anchors = words[1100:6612]
    assert len(anchors) == 5512 and not set(anchors) & set(keys + answers)
    cal = [states(i, [forms[0].format(w) for w in anchors]) for i in range(2)]
    cx, cr = cal[0][0], cal[1][0]
    Fm = orth(cr, cx, "format")
    Fs = orth(cr, shuf(cx), "format_shuffle")

    def rows(i, ws):
        m = models[i]
        h = (
            m.lm_head.weight[[vv[i][w] for w in ws]].float()
            * m.model.norm.weight.float()
        )
        return h / C[i][1][:5000].square().mean(1).sqrt().median()

    o, p = rows(0, anchors), rows(1, anchors)
    H = orth(o, p, "vocab")
    Hs = orth(shuf(o), p, "vocab_shuffle")
    H = H / stats["vocab"][0] ** 2
    Hs = Hs / stats["vocab_shuffle"][0] ** 2

    def proj(m, x):
        u = x[:5000].mean(0)
        return m - torch.outer(u, u @ m) / u.square().sum()

    maps = {
        "wiki": A,
        "wiki_center": proj(A, xr),
        "format": Fm,
        "format_center": proj(Fm, cr),
        "format_shuffle": proj(Fs, cr),
    }
    outs = {"wiki": B, "vocab": H, "vocab_shuffle": Hs}
    print(direction, "diagnostic maps locked", flush=True)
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

    def match(q):
        rank = (q > q.diag()[:, None]).sum(1) + 1
        return [
            int((rank == 1).sum()),
            float(rank.float().median()),
            float(rank.float().reciprocal().mean()),
        ]

    def nn(x, y):
        return match(F.normalize(centered(x)) @ F.normalize(centered(y)).T)

    out = dict(
        repos=repos,
        stats=stats,
        answers=answers,
        keys=keys,
        anchors=anchors,
        outs={},
        inputs={},
        trials=[],
    )
    for name, m in outs.items():
        v = writers[0][1] @ m
        raw = v @ rows(1, answers).T
        scores = logits(1, v)
        out["outs"][name] = dict(
            match=match(raw),
            full=int((scores.argmax(1) == ids[1]).sum()),
            cos=cos(v, writers[1][1]),
        )
    print(direction, out["outs"], flush=True)
    for n in (100, 1000):
        X = writers[0][0][:n]
        dual = solve(X, torch.eye(n, device="cuda"), 0.001)
        for k, M in maps.items():
            z = panels[1][0][0][:n] @ M
            raw = z @ dual
            out["inputs"][str(n) + k] = dict(
                key=nn(z, panels[0][0][0][:n]),
                cos=cos(centered(z), centered(X)),
                retrieval=match(raw),
                centered=match(centered(raw)),
                diag=float(raw.diag().mean()),
                sd=float(raw.std()),
                noise=float(raw.mean(0).std()),
            )
        y0 = list(range(100)) * (n // 100)
        rng.shuffle(y0)
        for ys in [y0, [(j + 47) % 100 for j in y0]]:
            y = torch.tensor(ys, device="cuda")
            d = write(0, y)
            ref = write(1, y)
            test = {}

            def measure(tag, e):
                def summary(j):
                    z = predict(1, j, e, n)
                    return [
                        int((z.argmax(1) == ids[1][y]).sum()),
                        int((z[:, ids[1]].argmax(1) == y).sum()),
                        float(F.cross_entropy(z, ids[1][y])),
                        z.argmax(1).tolist(),
                    ]

                zn = predict(1, 3, e, 512)
                test[tag] = dict(
                    scores=[summary(j) for j in range(3)],
                    cos=cos(e, ref),
                    flips=int((zn.argmax(1) != logits(1, hr[5000:]).argmax(1)).sum()),
                )

            for k, M in maps.items():
                for l, N in outs.items():
                    measure(k + "_" + l, M @ d @ N)
                measure(k + "_oracle", M @ dual @ writers[1][1][y])
            for l, N in outs.items():
                measure(
                    "oracle_" + l, solve(writers[1][0][:n], writers[0][1][y], 0.001) @ N
                )
            measure("direct", ref)
            out["trials"].append(dict(n=n, y=ys, tests=test))
            print(
                direction, n, test["format_center_vocab"]["scores"][0][:3], flush=True
            )
    return out


@app.local_entrypoint()
def main():
    texts = json.loads(Path(__file__).with_name("passages.json").read_text())
    for data in run.starmap([(i, texts) for i in (1, -1)], order_outputs=False):
        tag = data["repos"][0][0].split("/")[0]
        Path(__file__).with_name(f"probe_{tag}.json").write_text(json.dumps(data))

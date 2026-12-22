"""Two-way matrix transplant. All linear maps fitted before random facts exist."""

import modal, json
from pathlib import Path

app = modal.App("plato-weight-transfer")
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
    image=img, volumes={root: vol}, gpu="H100", memory=32768, cpu=5, timeout=1200
)
def run(direction, version):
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

    vv = list(map(vocab, toks))
    rr = random.Random(913)
    colors = "red green blue yellow orange black white brown purple pink".split()
    common = sorted((set(vv[0]) & set(vv[1])) - set(colors))
    rr.shuffle(common)
    print(direction, len(common), flush=True)
    keys = common[:100]
    controls = common[100:300]
    anchors = common[300:3372]
    assert len(anchors) == 3072
    forms = [
        "Codebook entry. Key: {}\nColor:",
        "The codebook color for {} is",
        "Key: {}\nAssigned color:",
        "Code word: {}",
        "If you had to associate a color with the word {}, what color would you choose? Answer:",
        "The usual color of {} is",
        "An article about {}",
    ]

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
        return h[0], h[2], h[1]

    def states(i, f, ws):
        hs = [
            capture(i, [forms[f].format(w) for w in ws[j : j + 128]])
            for j in range(0, len(ws), 128)
        ]
        return tuple(map(torch.cat, zip(*hs)))

    # Use calibration subjects only. Reject any readout calls during calibration.
    assert set(anchors).isdisjoint(keys + controls + colors)

    def center(x):
        return x - x.mean(0)

    def ridge(x, y, reg=0.01):
        a, b = center(x), center(y)
        if len(x) <= x.shape[1]:
            gram = a @ a.T
            gram.diagonal().add_(reg * gram.diagonal().mean())
            return a.T @ torch.linalg.solve(gram, b)
        gram = a.T @ a
        gram.diagonal().add_(reg * gram.diagonal().mean())
        return torch.linalg.solve(gram, a.T @ b)

    def rotation(x, y):
        # Row vectors x -> y. For wider matrices work in the observed spans.
        a, b = center(x), center(y)
        if len(a) < min(a.shape[1], b.shape[1]):
            # Drop the linearly dependent last row when determining the span.
            q = torch.linalg.qr(a[:-1].T).Q
            r = torch.linalg.qr(b[:-1].T).Q
            c = (a @ q).T @ (b @ r)
            u, _, vh = torch.linalg.svd(c, full_matrices=False, driver="gesvd")
            R = (q @ u) @ (vh @ r.T)
        else:
            u, _, vh = torch.linalg.svd(a.T @ b, full_matrices=False, driver="gesvd")
            R = u @ vh
        return R * (b.norm() / a.norm())

    def adjust(M, x, y):
        mu = x.mean(0)
        return M + torch.outer(mu, y.mean(0) - mu @ M) / mu.square().sum()

    def hide(*args):
        raise RuntimeError("Readout called during calibration")

    guards = [m.lm_head.register_forward_pre_hook(hide) for m in models]
    # Capture calibration examples separately from evaluation.
    cal = [[states(i, f, anchors) for f in [0, 4, 5]] for i in range(2)]
    a, b = [z[0][0] for z in cal]
    print(direction, "computing input maps", flush=True)
    Mi = adjust(ridge(b, a, 0.001), b, a)
    Ri = rotation(b, a)
    Mc = adjust(Mi, b, torch.zeros_like(a))
    print(direction, "computing output maps", flush=True)
    perm = torch.randperm(len(a))
    maps = {}
    for label, f in [("associate", 1), ("usual", 2)]:
        A, B = [z[f][1] for z in cal]
        O = rotation(A, B)
        C = ridge(A, B)
        maps[label + "_rot"] = (Ri, O)
        maps[label + "_mixed"] = (Mi, O)
        maps[label + "_ridge"] = (Mi, C)
        maps[label + "_center"] = (Mc, O)
        maps[label + "_center_ridge"] = (Mc, C)
        maps[label + "_shuffle"] = (Mc, rotation(A, B[perm]))
        print(direction, label, "ready", flush=True)
    for h in guards:
        h.remove()
    print("maps frozen", direction, flush=True)
    heads = [m.lm_head.weight.float() * m.model.norm.weight.float() for m in models]
    ids = []
    for t in toks:
        ci = [t.encode(" " + w, add_special_tokens=False) for w in colors]
        assert all(len(c) == 1 for c in ci)
        ids.append(torch.tensor([c[0] for c in ci], device="cuda"))
    xs = [[states(0, 0, keys + controls[:28])]]

    # Transpose convention: D is input x output, B receives M @ D @ P.T
    def predict(i, x, h, d):
        y = h + x @ d if d is not None else h
        return F.normalize(y, dim=1) * y.shape[1] ** 0.5 @ heads[i].T

    def train(i, y):
        x, h, _ = xs[i][0]
        x = x[:100]
        h = h[:100]
        d = torch.zeros((x.shape[1], h.shape[1]), device="cuda", requires_grad=True)
        opt = torch.optim.AdamW([d], lr=0.0005, weight_decay=0.0)
        for j in range(80):
            z = predict(i, x, h, d)
            loss = F.cross_entropy(z, ids[i][y])
            if loss.item() < 0.01:
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return d.detach()

    @torch.no_grad()
    def install_eval(i, d, y):
        m = models[i]
        w = m.model.layers[-1].mlp.down_proj.weight
        save = w.clone()
        if d is not None:
            w.copy_(w.float() + d.T)

        def actual(f, ws):
            data = toks[i](
                [forms[f].format(w) for w in ws],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")
            return m(**data, use_cache=False, logits_to_keep=1).logits[:, -1].float()

        try:
            scores = []
            for f in range(4):
                z = actual(f, keys)
                sub = z[:, ids[i]]
                scores.append(
                    dict(
                        exact=int((z.argmax(1) == ids[i][y]).sum()),
                        choice=int((sub.argmax(1) == y).sum()),
                        nll=float(F.cross_entropy(z, ids[i][y])),
                        pick=sub.argmax(1).tolist(),
                        prediction=z.argmax(1).tolist(),
                    )
                )
            prob = actual(0, controls)
            cc = actual(6, controls)
            if i not in baseline:
                baseline[i] = (prob, cc)
            a, b = baseline[i]
            return dict(
                scores=scores,
                collateral=dict(
                    flips=int((a.argmax(1) != prob.argmax(1)).sum()),
                    kl=float(
                        F.kl_div(
                            prob.log_softmax(1), a.softmax(1), reduction="batchmean"
                        )
                    ),
                    neutral_flips=int((b.argmax(1) != cc.argmax(1)).sum()),
                    neutral_kl=float(
                        F.kl_div(cc.log_softmax(1), b.softmax(1), reduction="batchmean")
                    ),
                ),
            )
        finally:
            w.copy_(save)

    baseline = {}
    report = dict(
        repos=repos,
        forms=forms,
        colors=colors,
        keys=keys,
        controls=controls,
        anchors=anchors,
        results=[],
    )
    for s in [989, 651, 823]:
        yy = list(range(10)) * 10
        random.Random(s).shuffle(yy)
        y = torch.tensor(yy, device="cuda")
        row = dict(seed=s, y=yy)

        def record(tag, i, d):
            row[tag] = install_eval(i, d, y)
            print(
                direction, s, tag, [e["exact"] for e in row[tag]["scores"]], flush=True
            )

        record("base", 1, None)
        record("source_base", 0, None)
        ds = train(0, y)
        record("donor", 0, ds)
        for tag, (M, O) in maps.items():
            d = (M @ ds) @ O
            record(tag, 1, d)
            if "_center" in tag or "_shuffle" in tag:
                record(tag + "_4", 1, d * 4)
        report["results"].append(row)
    report["seconds"] = time.monotonic() - start
    return report


@app.local_entrypoint()
def main(version: str = "variation"):
    for r in run.starmap([(1, version), (-1, version)]):
        name = r["repos"][0][0].split("/")[0]
        Path(__file__).with_name(f"{version}_{name}.json").write_text(json.dumps(r))

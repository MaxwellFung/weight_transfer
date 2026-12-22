"""Two-way matrix transplant. Diagnostic replay. Maps exclude all target keys and answers."""

import modal, json
from pathlib import Path

app = modal.App("plato-whole-mlp")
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
def run(i, j, held):
    import torch, random, time
    import torch.nn.functional as F

    torch.set_grad_enabled(False)
    t = time.time()
    D, R = [
        torch.load(
            root + f"/transfer_audit_a/{q}.pt", map_location="cuda", weights_only=True
        )
        for q in (i, j)
    ]
    assert D["test"] == R["test"]
    keys, answers, anc = D["test"][:1000], D["test"][1000:], D["anc"][:4000]
    assert len(set(anc + keys + answers)) == len(anc) + 1100

    def panel(m, k, words):
        names, v = m["panels"][k]
        lookup = {w: i for i, w in enumerate(names)}
        return [q[[lookup[w] for w in words]].float() for q in v]

    def ids(m, words):
        v = dict(zip(m["words"], m["ids"]))
        return torch.tensor([v[w] for w in words], device="cuda")

    def rms(m):
        return m["prose"][1].float().square().mean(1).sqrt().median()

    def rows(m, words):
        z = m["head"][ids(m, words)].float() * m["norm"].float() / rms(m)
        return z - z.mean(1, keepdim=True) if m["bias"] is not None else z

    def solve(x, b, lam):
        g = x @ x.T
        g.diagonal().add_(g.diagonal().mean() * lam)
        return x.T @ torch.linalg.solve(g, b)

    def center(x):
        return x - x.mean(0)

    def eye(n):
        return torch.eye(n, device="cuda")

    def remove(x, m):
        u = m.mean(0)
        return x - torch.outer(x @ u, u) / u.square().sum()

    def orth(x, y):
        x, y = center(x), center(y)
        if min(x.shape[1], y.shape[1]) > len(x):
            a, b = torch.linalg.qr(x.T)
            c, d = torch.linalg.qr(y.T)
            u, _, v = torch.linalg.svd(b @ d.T, full_matrices=False, driver="gesvd")
            q = (a @ u[:, :-1]) @ (v[:-1] @ c.T)
        else:
            u, _, v = torch.linalg.svd(x.T @ y, full_matrices=False, driver="gesvd")
            q = u @ v
        return q, torch.linalg.vector_norm(y) / torch.linalg.vector_norm(x @ q)

    def logits(m, h):
        h = h.bfloat16()
        if m["bias"] is None:
            a = h.float()
            h = (
                a * torch.rsqrt(a.square().mean(1, keepdim=True) + m["eps"])
            ).bfloat16() * m["norm"]
        else:
            h = F.layer_norm(h, (h.shape[1],), m["norm"], m["bias"], m["eps"])
        return h @ m["head"].T

    def one(m, h):
        return torch.cat([logits(m, x).argmax(1) for x in h.split(256)])

    x = panel(D, 0, anc)[0]
    zs = [panel(R, k, anc)[0] for k in range(3)]
    z = zs[0]
    pr = R["prose"][0].float()
    mat, s = orth(z, x)
    mat = mat * s
    o, p = rows(D, anc), rows(R, anc)
    q, r = orth(o, p)
    H = q / r
    hd = rows(D, answers)
    V = 20 * solve(hd, eye(100), 0.0001).T
    X = panel(D, 0, keys)[0]
    Z = [panel(R, k, keys) for k in range(6)]
    dual = solve(remove(X, D["prose"][0].float()), eye(1000), 0.001)
    trueids = ids(R, answers)
    win = R["window"]
    _wx, wh, wt = [win[0].float(), win[1].float(), win[2]]

    def prose(h):
        top = []
        loss = []
        for hh, tt in zip(h.split(256), wt.split(256)):
            log = logits(R, hh).float()
            loss.append(F.cross_entropy(log, tt, reduction="none"))
            top.append(log.argmax(1))
        return torch.cat(top), float(torch.cat(loss).mean())

    orig, nll = prose(wh)

    def orthoproject(x, U):
        u = torch.linalg.qr(U.T)[0]
        return x - u @ (u.T @ x)

    def learn(views, reg, protect, method="ridge"):
        # Learn a single linear preconditioner from calibration activations only.
        means = torch.stack([u.mean(0) for u in views])
        if method == "orth":
            w = mat
        else:
            g = sum(center(z).T @ center(z) for z in views)
            b = sum(center(z).T @ center(x) for z in views)
            lam = g.diagonal().mean() * reg
            if protect:
                # normalize each branch to match total energy
                gg = pr.T @ pr
                g += gg * (protect * g.diagonal().mean() / gg.diagonal().mean())
            g.diagonal().add_(lam)
            w = torch.cholesky_solve(
                b.double(), torch.linalg.cholesky(g.double())
            ).float()
        return orthoproject(w, means)

    rng = random.Random(217338)
    ys = list(range(100)) * 10
    rng.shuffle(ys)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download

    def load(k):
        repo, rev = R["repos"][k]
        path = snapshot_download(repo, revision=rev, local_files_only=True)
        m = (
            AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
            .cuda()
            .eval()
        )
        tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return m, tok

    donor, dt = load(i)
    recipient, rt = load(j)
    layer = recipient.model.layers[-1]
    dm = donor.model.layers[-1].mlp
    rm = layer.mlp

    def inputs(m, t, texts, window=False):
        l = m.model.layers[-1]
        out = []

        def pre(mod, args):
            v = args[0]
            out.append((v.flatten(0, 1) if window else v[:, -1]).contiguous())

        hooks = [
            a.register_forward_pre_hook(pre)
            for a in [l.post_attention_layernorm, l.mlp]
        ]
        try:
            if window:
                idx = torch.tensor(
                    [t.encode(w, add_special_tokens=False)[:65] for w in texts],
                    device="cuda",
                )
                assert torch.equal(idx[:, 1:].flatten(), wt)
                m.model(input_ids=idx[:, :64], use_cache=False)
            else:
                for q in range(0, len(texts), 128):
                    batch = t(
                        texts[q : q + 128],
                        padding=True,
                        return_tensors="pt",
                        add_special_tokens=False,
                    ).to("cuda")
                    batch["position_ids"] = (
                        batch.attention_mask.cumsum(1) - 1
                    ).clamp_min(0)
                    m.model(**batch, use_cache=False)
        finally:
            for handle in hooks:
                handle.remove()
        return torch.cat(out[::2]), torch.cat(out[1::2])

    def sentences(ws, l=0):
        return [R["forms"][l].format(w) for w in ws]

    dc = inputs(donor, dt, sentences(anc))[1].float()
    rc = inputs(recipient, rt, sentences(anc))[1].float()
    m, s = orth(rc, dc)
    rngperm = torch.randperm(
        len(rc), device="cuda", generator=torch.Generator(device="cuda").manual_seed(77)
    )
    u, v = orth(rc, dc[rngperm])

    def ridge(a, b):
        g = a.T @ a
        g.diagonal().add_(0.1 * g.diagonal().mean())
        return torch.linalg.solve(g, a.T @ b)

    maps = {}
    for key, P in [
        ("rotation", m * s),
        ("ridge", ridge(center(rc), center(dc))),
        ("shuffled", u * v),
    ]:
        maps[key] = (P, dc.mean(0) - rc.mean(0) @ P)
    maps["linear"] = (m * s, torch.zeros_like(dc[0]))
    base = dm.down_proj.weight.float().T
    g = dm.gate_proj.weight.float().T
    up = dm.up_proj.weight.float().T

    def folded(P, bias):
        return [(P @ w).T.contiguous().bfloat16() for w in (g, up)] + [
            (bias @ w).bfloat16() for w in (g, up)
        ]

    folds = {k: folded(*p) for k, p in maps.items()}

    def hidden(data, inpt):
        a, b, c, d = data
        return F.silu(F.linear(inpt, a, c)) * F.linear(inpt, b, d)

    T = learn(zs, 0.1, 1)
    M = learn([z], 0, 0, "orth")
    print(i, "maps done", time.time() - t, flush=True)
    r0, xx = inputs(recipient, rt, sentences(keys))
    r1, xxx = inputs(recipient, rt, sentences(keys, 3))
    rw, xw = inputs(recipient, rt, held, True)
    residual = torch.cat([r0, r1, rw])
    xs = torch.cat([xx, xxx, xw])
    native = rm(xs)
    before = residual + native

    def metrics(h, goal):
        y = one(R, h[:2000])
        pp, loss = prose(h[2000:])
        return dict(
            hits=int((y[:1000] == goal).sum()),
            correct=(y[:1000] == goal).int().tolist(),
            reword=int((y[1000:] == goal).sum()),
            prose_nll=loss,
            flips=int((pp != orig).sum()),
            unique=int(y[:1000].unique().numel()),
        )

    out = dict(
        direction=[i, j],
        nll=nll,
        results=[],
        check={},
        maps={},
        keys=keys,
        answers=answers,
    )
    out["check"]["base_diff"] = int((one(R, before[:1000]) != one(R, Z[0][1])).sum())
    out["check"]["prose_diff"] = int((prose(before[2000:])[0] != orig).sum())
    print("checks", out["check"], flush=True)
    DH = base @ H
    alts = {k: hidden(f, xs) for k, f in folds.items()}

    def install(key, w):
        a, b, c, d = folds[key]
        module = torch.nn.Module()
        module.gate_proj = torch.nn.Linear(
            a.shape[1], a.shape[0], device="cuda", dtype=torch.bfloat16
        )
        module.up_proj = torch.nn.Linear(
            b.shape[1], b.shape[0], device="cuda", dtype=torch.bfloat16
        )
        module.down_proj = torch.nn.Linear(
            w.shape[0], w.shape[1], bias=False, device="cuda", dtype=torch.bfloat16
        )
        for lin, weight, bias in [(module.gate_proj, a, c), (module.up_proj, b, d)]:
            lin.weight.copy_(weight)
            lin.bias.copy_(bias)
        module.down_proj.weight.copy_(w.T)
        module.forward = lambda x: module.down_proj(
            F.silu(module.gate_proj(x)) * module.up_proj(x)
        )
        layer.mlp = module
        try:
            ps = []
            for q0 in range(0, 1000, 128):
                batch = rt(
                    sentences(keys[q0 : q0 + 128]),
                    padding=True,
                    return_tensors="pt",
                    add_special_tokens=False,
                ).to("cuda")
                batch["position_ids"] = (batch.attention_mask.cumsum(1) - 1).clamp_min(
                    0
                )
                ps.append(
                    recipient(**batch, logits_to_keep=1, use_cache=False)
                    .logits[:, -1]
                    .argmax(1)
                )
            return torch.cat(ps)
        finally:
            layer.mlp = rm

    for n, y in enumerate(
        [torch.tensor(ys, device="cuda"), (torch.tensor(ys, device="cuda") + 41) % 100]
    ):
        goal = trueids[y]
        D0 = dual @ V[y]
        D1 = D0 @ H
        rec = dict(base=metrics(before, goal), skip=metrics(residual, goal))
        for k, f in [("rotation_delta", M), ("protected_delta", T)]:
            for gain in [1, 16, 64]:
                W = rm.down_proj.weight.float().T + gain * (f @ D1)
                h = residual + F.linear(
                    F.silu(rm.gate_proj(xs)) * rm.up_proj(xs), W.T.bfloat16()
                )
                rec[f"{k}_{gain}"] = metrics(h, goal)
        for k, hidden0 in alts.items():
            centerkeys = hidden(folds[k], rc.bfloat16()).float().mean(0)
            coeff = hidden0[:1000].float() @ dual
            out["maps"][k] = [
                int((a.argmax(1) == torch.arange(1000, device="cuda")).sum())
                for a in [coeff, coeff - centerkeys @ dual]
            ]
            # include an explicitly marked optional constant correction
            for gain in [0, 1, 4, 16, 64]:
                W = (DH + gain * D1).bfloat16()
                h = residual + F.linear(hidden0, W.T)
                score = metrics(h, goal)
                if k in ("rotation", "ridge", "linear") and gain in (16, 64):
                    live = install(k, W)
                    score["installed"] = int((live == goal).sum())
                    score["diff"] = int((live != one(R, h[:1000])).sum())
                rec[f"{k}_{gain}"] = score
                if gain:
                    add = F.linear(hidden0, (gain * D1).T.bfloat16())
                    ab = one(R, (residual + add)[:1000])
                    act = one(R, h[:1000])
                    score["no_base"] = int((ab == goal).sum())
                    score["same"] = int((ab == act).sum())
                    score["dominance"] = float(
                        (
                            add[:1000].float().norm(dim=1)
                            / (residual[:1000] + F.linear(hidden0[:1000], DH.T.bfloat16()))
                            .float()
                            .norm(dim=1)
                        ).median()
                    )
                    # Diagnostics separate input bias in donor write from inherited MLP.
                    rec[f"{k}_offset_{gain}"] = metrics(
                        h - (gain * centerkeys @ D1).bfloat16(), goal
                    )
        # Does the original donor background help if we keep the successful recipient-derived write?
        for gain in [16, 64]:
            strong = (gain * (Z[0][0] @ T @ D1)).bfloat16()
            for tag, bg in [
                ("native", native[:1000]),
                ("zero", 0),
                ("donor", F.linear(alts["rotation"][:1000], DH.T.bfloat16())),
            ]:
                rec[f"hybrid_{tag}_{gain}"] = int(
                    (one(R, r0 + bg + strong) == goal).sum()
                )
        out["results"].append(rec)
        print(
            i,
            n,
            {
                k: v["hits"]
                for k, v in rec.items()
                if k.endswith("_16") and isinstance(v, dict)
            },
            flush=True,
        )
    return out


@app.local_entrypoint()
def main():
    held = json.loads(Path("eval_text.json").read_text())
    for a in run.starmap([(0, 1, held), (1, 0, held)], order_outputs=False):
        i, j = a["direction"]
        Path(f"whole_{i}{j}.json").write_text(json.dumps(a))

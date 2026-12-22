"""Two-way matrix transplant. Diagnostic replay. Maps exclude all target keys and answers."""

import modal, json
from pathlib import Path

app = modal.App("plato-two-map-control")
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
def run(i, j, held, docs):
    import torch, random
    import torch.nn.functional as F

    torch.set_grad_enabled(False)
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

    P = m * s
    maps = {
        "tied": (P, dc.mean(0) - rc.mean(0) @ P, m.T / s),
        "strict": (P, torch.zeros_like(dc[0]), m.T / s),
        "shuffle": (u * v, dc.mean(0) - rc.mean(0) @ (u * v), u.T / v),
    }
    # The output is a residual increment so no constant offset is added on exit.
    print(i, "frozen", float(s), flush=True)
    q, scale = orth(rows(D, anc), rows(R, anc))
    maps = {"two": (P, dc.mean(0) - rc.mean(0) @ P, q / scale)}
    trueids = ids(R, answers)
    V = 20 * solve(rows(D, answers), eye(100), 0.0001).T
    r0, xx = inputs(recipient, rt, sentences(keys))
    r1, xxx = inputs(recipient, rt, sentences(keys, 3))
    rw, xw = inputs(recipient, rt, held, True)
    residual = torch.cat([r0, r1, rw])
    xs = torch.cat([xx, xxx, xw])
    dr, dx = inputs(donor, dt, sentences(keys))
    prose_in = inputs(donor, dt, docs)[1]
    origweights = [l.weight.float().T for l in [dm.gate_proj, dm.up_proj, dm.down_proj]]

    def hidden(data, inpt):
        a, b, c, d = data
        return F.silu(F.linear(inpt, a, c)) * F.linear(inpt, b, d)

    def make(g, up, p, b):
        return [(p @ w).T.contiguous().bfloat16() for w in (g, up)] + [
            (b @ w).bfloat16() for w in (g, up)
        ]

    def native(g, up, x):
        return F.silu(x @ g.bfloat16()) * (x @ up.bfloat16())

    out = dict(
        direction=[i, j],
        scale=float(s),
        keys=keys,
        answers=answers,
        nll=nll,
        variants={},
        answer_only={},
    )
    for name, (_, _, exitmap) in maps.items():
        raw = logits(R, V @ exitmap)
        out["answer_only"][name] = [
            int((raw.argmax(1) == trueids).sum()),
            int((raw[:, trueids].argmax(1) == torch.arange(100, device="cuda")).sum()),
        ]

    def measure(h, goal):
        pred = one(R, h[:2000])
        pp, loss = prose(h[2000:])
        return dict(
            hits=int((pred[:1000] == goal).sum()),
            choice=int((logits(R, h[:1000])[:, trueids].argmax(1) == y).sum()),
            reword=int((pred[1000:] == goal).sum()),
            flips=int((pp != orig).sum()),
            loss=loss - nll,
            unique=int(pred[:1000].unique().numel()),
            correct=(pred[:1000] == goal).int().tolist(),
        )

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

    for seed in [0, 111, 222, 333]:
        if seed == 0:
            g, up, base = origweights
        else:
            torch.manual_seed(seed)
            g, up, base = [
                torch.randn_like(w) * w.square().mean().sqrt() for w in origweights
            ]
        x = native(g, up, dx)
        dual = solve(
            remove(x.float(), native(g, up, prose_in).float()), eye(1000), 0.001
        )
        folds = {k: make(g, up, p, b) for k, (p, b, _) in maps.items()}
        cache = {k: hidden(f, xs) for k, f in folds.items()}
        var = dict(address={}, runs=[])
        for k, z in cache.items():
            a = z[:1000].float() @ dual
            var["address"][k] = int(
                (a.argmax(1) == torch.arange(1000, device="cuda")).sum()
            )
        for n, y in enumerate(
            [
                torch.tensor(ys, device="cuda"),
                (torch.tensor(ys, device="cuda") + 41) % 100,
            ]
        ):
            goal = trueids[y]
            d = dual @ V[y]

            def donor_hits(gain):
                return (
                    one(D, dr + x @ (base + gain * d).bfloat16()) == ids(D, answers)[y]
                )

            prior = donor_hits(1)
            # Match on donor acquisition only; repeat with unadjusted size.
            target = (
                int(out["variants"][0]["runs"][n]["donor"])
                if seed
                else int(prior.sum())
            )
            lo, hi = 0.0, 1.0
            if seed:
                while int(donor_hits(hi).sum()) < target and hi < 128:
                    hi *= 2
                for _ in range(13):
                    mid = (lo + hi) / 2
                    if int(donor_hits(mid).sum()) < target:
                        lo = mid
                    else:
                        hi = mid
            rec = dict(
                donor=int(prior.sum()),
                matched=int(donor_hits(hi).sum()),
                factor=hi,
                tests={},
            )
            for k, z in cache.items():
                J = maps[k][2]
                for gain in [16, 64]:
                    W = ((base + gain * d) @ J).bfloat16()
                    h = residual + z @ W
                    q = measure(h, goal)
                    if gain in [16, 64] and (
                        k == "two" or (k == "strict" and seed == 0)
                    ):
                        live = install(k, W)
                        q["live"] = int((live == goal).sum())
                        q["mismatch"] = int((live != one(R, h[:1000])).sum())
                    if seed and gain in [16, 64]:
                        adj = ((base + gain * hi * d) @ J).bfloat16()
                        q["adjusted"] = measure(residual + z @ adj, goal)
                        if k == "two" and gain == 64:
                            q["adjusted"]["live"] = int((install(k, adj) == goal).sum())
                    rec["tests"][k + str(gain)] = q
            var["runs"].append(rec)
        out["variants"][seed] = var
        print(
            i,
            seed,
            var["address"],
            [
                (r["donor"], r["matched"], r["tests"]["two64"]["hits"])
                for r in var["runs"]
            ],
            flush=True,
        )
    return out


@app.local_entrypoint()
def main():
    held = json.loads(Path("eval_text.json").read_text())
    docs = [q for q, _ in json.loads(Path("../passages.json").read_text())][:5000]
    for a in run.starmap([(0, 1, held, docs), (1, 0, held, docs)], order_outputs=False):
        i, j = a["direction"]
        Path(f"untied_{i}{j}.json").write_text(json.dumps(a))

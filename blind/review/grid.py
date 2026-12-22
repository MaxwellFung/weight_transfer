"""Two-way matrix transplant. Diagnostic replay. Maps exclude all target keys and answers."""

import modal, json
from pathlib import Path

app = modal.App("plato-grid")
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
def run(i, j, original, pilot):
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
    keys, answers, anc = (
        (original["keys"], original["answers"], original["anchors"][:5000])
        if pilot
        else (D["test"][:1000], D["test"][1000:], D["anc"][:4000])
    )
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
    hd, hr = [rows(m, answers) for m in [D, R]]
    V = 20 * solve(hd, eye(100), 0.0001).T
    Vr = 20 * solve(hr, eye(100), 0.0001).T
    X = panel(D, 0, keys)[0]
    Z = [panel(R, k, keys) for k in range(6)]
    dual = solve(remove(X, D["prose"][0].float()), eye(1000), 0.001)
    rd = solve(remove(Z[0][0], pr), eye(1000), 0.001)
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
    ax, ah = [v.float() for v in R["arithmetic"]]
    ar = one(R, ah)
    correct = ar == torch.tensor(R["digits"], device="cuda")
    ix, ih = panel(R, 0, anc[:256])
    # Same cue, new subject, outside the calibration bank
    unknown = [
        w for w in D["words"] if w in R["words"] and w not in set(keys + answers + anc)
    ]
    if not pilot:
        unknown = D["anc"][4000:4256]
    if unknown:
        ix, ih = panel(R, 0, unknown[:256])
    else:
        _ix, ih = Z[5][0][:256], Z[5][1][:256]
    one(R, ih)
    out = dict(
        direction=[i, j],
        pilot=pilot,
        keys=keys,
        answers=answers,
        anc=anc,
        prose=nll,
        arith=int(correct.sum()),
        unknown=bool(unknown),
        tests={},
        address={},
        output=int((one(R, V @ H) == trueids).sum()),
    )

    def match(c):
        return int((c.argmax(1) == torch.arange(len(c), device="cuda")).sum())

    def cosine(x, y):
        return F.normalize(center(x)) @ F.normalize(center(y)).T

    out["address"]["raw_aligned_cosine"] = match(cosine(Z[0][0] @ mat, X))
    out["address"]["no_center"] = match(Z[0][0] @ mat @ dual)
    out["address"]["recipient_self"] = match(Z[0][0] @ rd)
    out["address"]["shuffled_keys"] = match(Z[0][0] @ mat @ dual.roll(1, 1))
    print(i, j, "start", out["address"], time.time() - t, flush=True)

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

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download

    # Disjoint components. 80 x 50 unique training pairs and separate evaluation pairs.
    bank = [a + " " + b for a in anc[:80] for b in anc[80:130]]
    grid0 = [a + " " + b for a in keys[:40] for b in keys[40:65]]
    grid1 = [a + " " + b for a in keys[120:160] for b in keys[160:185]]
    swaps = [b + " " + a for a in keys[120:160] for b in keys[160:185]]
    sparse = [a + " " + b for a, b in zip(keys[:500], keys[500:])]

    def fetch(m):
        repo, rev = m["repos"][i if m is D else j]
        path = snapshot_download(repo, revision=rev, local_files_only=True)
        model = (
            AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
            .cuda()
            .eval()
        )
        tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        def readout(text):
            vals = []

            def fn(l, a):
                vals.append(a[0][:, -1].float())

            h = model.model.layers[-1].mlp.down_proj.register_forward_pre_hook(fn)
            h2 = model.model.norm.register_forward_pre_hook(fn)
            try:
                for j in range(0, len(text), 128):
                    ss = [m["forms"][0].format(w) for w in text[j : j + 128]]
                    b = tok(
                        ss, padding=True, add_special_tokens=False, return_tensors="pt"
                    ).to("cuda")
                    b["position_ids"] = (b.attention_mask.cumsum(1) - 1).clamp_min(0)
                    model.model(**b, use_cache=False)
            finally:
                h.remove()
                h2.remove()
            return torch.cat(vals[::2]), torch.cat(vals[1::2])

        return [readout(u) for u in [bank, grid0, grid1, swaps, sparse]]

    # Always capture in fixed Qwen, Smol order.
    data = fetch(D if i == 0 else R), fetch(D if i == 1 else R)
    dc, rc = data[i], data[j]
    assert dc[0][0].shape == x.shape and rc[0][0].shape == z.shape
    mat0 = learn([z], 0, 0, "orth")
    x, z = dc[0][0], rc[0][0]
    mat, s = orth(z, x)
    mat = mat * s
    candidates = {
        "single": mat0,
        "pairs": learn([z], 0, 0, "orth"),
        "ridge": learn([z], 0.1, 0),
    }

    rng = random.Random(7016)
    for q in [1, 2, 4]:
        X, h = dc[q]
        Z, g = rc[q]
        n = len(X)
        ys = list(range(100)) * (n // 100)
        rng.shuffle(ys)
        y = torch.tensor(ys, device="cuda")
        ref = solve(remove(X, D["prose"][0].float()), eye(n), 0.001)
        selfref = solve(remove(Z, pr), eye(n), 0.001)

        def assess(c):
            return int((c.argmax(1) == torch.arange(n, device="cuda")).sum())

        def hits(u):
            return int((one(R, g + u) == trueids[y]).sum())

        res = dict(
            selfmatch=assess(Z @ selfref),
            direct=hits(Z @ selfref @ Vr[y]),
            donor=int((one(D, h + X @ ref @ V[y]) == ids(D, answers)[y]).sum()),
        )
        res["regularization"] = {}
        for penalty in [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10]:
            k = solve(remove(X, D["prose"][0].float()), eye(n), penalty)
            c = Z @ mat0 @ k
            update = c @ (V @ H)[y]
            res.setdefault("gain", {})[str(penalty)] = {
                str(gain): hits(gain * update)
                for gain in [1, 4, 16, 64, 256, 1024, 4096]
            }
            res["regularization"][str(penalty)] = [
                assess(c),
                assess(center(c)),
                hits(16 * c @ (V @ H)[y]),
            ]
        for tag, m in candidates.items():
            c = Z @ m @ ref
            item = dict(
                match=assess(c),
                hits=hits(16 * c @ (V @ H)[y]),
                nn=assess(cosine(Z @ m, X)),
            )
            if q == 2:
                rev = rc[3][0] @ m @ ref
                item.update(
                    reversed=assess(rev), order=int((c.diag() > rev.diag()).sum())
                )
            if q != 4:
                a = torch.arange(1000, device="cuda")
                item["first"] = int((c.argmax(1) // 25 == a // 25).sum())
                item["second"] = int((c.argmax(1) % 25 == a % 25).sum())
            res[tag] = item
        out[str(q)] = res
        print(i, j, q, res, flush=True)
    return out


@app.local_entrypoint()
def main():
    for data in run.starmap(
        [(0, 1, None, False), (1, 0, None, False)], order_outputs=False
    ):
        i, j = data["direction"]
        Path(f"grid_{i}{j}.json").write_text(json.dumps(data))

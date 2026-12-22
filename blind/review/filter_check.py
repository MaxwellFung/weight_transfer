"""Two-way matrix transplant. Diagnostic replay. Maps exclude all target keys and answers."""

import modal, json
from pathlib import Path

app = modal.App("plato-audit-filter")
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
    20 * solve(hr, eye(100), 0.0001).T
    X = panel(D, 0, keys)[0]
    Z = [panel(R, k, keys) for k in range(6)]
    dual = solve(remove(X, D["prose"][0].float()), eye(1000), 0.001)
    rd = solve(remove(Z[0][0], pr), eye(1000), 0.001)
    trueids = ids(R, answers)
    win = R["window"]
    wx, wh, wt = [win[0].float(), win[1].float(), win[2]]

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
        ix, ih = Z[5][0][:256], Z[5][1][:256]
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

    # Diagnostic switch, separate from ungated weights.
    mu = F.normalize(torch.stack([v.mean(0) for v in zs]))

    def gate(a):
        return ((F.normalize(a) @ mu.T).amax(1) > 0.90).float()[:, None]

    rng = random.Random(217338)
    ys = list(range(100)) * 10
    rng.shuffle(ys)
    labels = [torch.tensor(ys, device="cuda")]
    if not pilot:
        labels.append((labels[0] + 41) % 100)

    # Reject off-template contexts using lower tail of positive calibration prompts.
    # Score unfamiliar agents with a margin test that does not use an answer list.
    thresholds = torch.stack(
        [(F.normalize(v) @ mu[k]).quantile(0.01) for k, v in enumerate(zs)]
    )

    def close(a):
        return ((F.normalize(a) @ mu.T) >= thresholds[None, :]).any(1)

    T = learn(zs, 0.1, 1)
    out["results"] = []
    for y in labels:
        edit = 16 * T @ (dual @ V[y]) @ H
        true = trueids[y]

        def probe(a, h):
            orig = one(R, h)
            scores = []
            pred = []
            for x, u in zip(a.split(256), h.split(256)):
                v = logits(R, u + x @ edit).float()
                top, idx = v.topk(2)
                scores.append(top[:, 0] - top[:, 1])
                pred.append(idx[:, 0])
            return close(a), torch.cat(scores), torch.cat(pred), orig

        off = probe(ix, ih)
        threshold = off[1][:128].quantile(0.95)

        def assess(v, keep_valid=False):
            b, s, p, o = v
            keep = b & (s > threshold)
            outp = torch.where(keep, p, o)
            data = dict(
                open=int(keep.sum()),
                changes=int((outp != o).sum()),
                within=int(b.sum()),
            )
            if keep_valid:
                data.update(
                    hits=int((outp == true).sum()),
                    correct_accepted=int(((p == true) & keep).sum()),
                )
            return data

        out["results"].append(
            dict(
                thresh=float(threshold),
                unknown=assess([v[128:] for v in off]),
                prose=assess(probe(wx, wh)),
                arith=assess(probe(ax, ah)),
                forms=[assess(probe(a, h), k != 5) for k, (a, h) in enumerate(Z)],
            )
        )
    print(i, j, out["results"][0], flush=True)
    return out


@app.local_entrypoint()
def main():
    for data in run.starmap(
        [
            (i, j, None, False)
            for i, j in [(0, 1), (1, 0), (2, 0), (2, 1), (0, 2), (1, 2)]
        ],
        order_outputs=False,
    ):
        i, j = data["direction"]
        Path(f"filter_{i}{j}.json").write_text(json.dumps(data))

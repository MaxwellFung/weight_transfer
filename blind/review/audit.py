"""Two-way matrix transplant. Diagnostic replay. Maps exclude all target keys and answers."""

import modal, json
from pathlib import Path

app = modal.App("plato-audit-run")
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
    other = one(R, ih)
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

    def evaluate(tag, features, values, gains):
        out["address"][tag] = [match(a @ features) for a, h in Z]
        out["tests"][tag] = []
        for y in labels:
            edit = features @ values[y]
            goal = trueids[y]
            row = {}
            for gain in gains:

                def delta(a):
                    return gain * (a @ edit) * (gate(a) if tag == "gated" else 1)

                def test(a, h):
                    b = one(R, h + delta(a))
                    return (b == goal).int().cpu().tolist()

                preds = [test(a, h) for a, h in Z[:5]]
                top, loss = prose(wh + delta(wx))
                changes = one(R, ah + delta(ax))
                row[str(gain)] = dict(
                    scores=[sum(v) for v in preds],
                    hits=preds[0],
                    flips=int((top != orig).sum()),
                    nll=loss - nll,
                    arith=int(((changes == ar) & correct).sum()),
                    near=int(
                        (one(R, Z[5][1] + delta(Z[5][0])) != one(R, Z[5][1])).sum()
                    ),
                    other=int((one(R, ih + delta(ix)) != other).sum()),
                )
            out["tests"][tag].append(row)
            print(
                i,
                j,
                tag,
                [(g, q["scores"][:4], round(q["nll"], 2)) for g, q in row.items()],
                flush=True,
            )

    f = learn([z], 0, 0, "orth") @ dual
    evaluate("rotation", f, V @ H, [1, 16])
    if not pilot:
        evaluate(
            "shuffle",
            f[:, torch.randperm(1000, generator=torch.Generator().manual_seed(113))],
            V @ H,
            [16],
        )
        evaluate("direct", rd, Vr, [1])
        px, ph = [v.float() for v in D["pairs"]]
        qx, qh = [v.float() for v in R["pairs"]]
        out["address"]["two_words"] = match(
            qx
            @ learn([z], 0, 0, "orth")
            @ solve(remove(px, D["prose"][0].float()), eye(1000), 0.001)
        )
        out["address"]["word_overlap_control"] = match(qx @ f)
        evaluate("multi", learn(zs, 0.1, 0) @ dual, V @ H, [16])
        protected = learn(zs, 0.1, 1) @ dual
        evaluate("protected", protected, V @ H, [16])
        evaluate("gated", protected, V @ H, [16])
        evaluate("key_only_oracle", f, Vr, [16])
        evaluate("value_only_oracle", rd, V @ H, [4])
        # An unrelated donor as well as embeddings-only controls.
        cd, cr = [
            torch.load(
                root + f"/transfer_audit_a/control{m}.pt",
                map_location="cuda",
                weights_only=True,
            )
            for m in (i, j)
        ]
        for name in ["embed", "random_body", "random_all"]:

            def pieces(c):
                a = c[name].float()
                return a[:4000], a[-1000:]

            u, v = pieces(cd)
            w, tst = pieces(cr)
            q, scale = orth(w, u)
            pred = tst @ orthoproject(q * scale, w.mean(0)[None])
            out["address"][name] = match(pred @ solve(center(v), eye(1000), 0.001))
            out["address"][name + "_nearest"] = match(cosine(pred, v))
        gx, gh = [v.float() for v in cd["grid"]]
        gy, gr = [v.float() for v in cr["grid"]]
        griddual = solve(remove(gx, D["prose"][0].float()), eye(1000), 0.001)
        gridf = learn([z], 0, 0, "orth") @ griddual
        out["address"]["grid"] = match(gy @ gridf)
        out["address"]["grid_reword"] = match(cr["query"][0].float() @ gridf)
        idx = (gy @ gridf).argmax(1)
        target = torch.arange(1000, device="cuda")
        out["address"]["grid_first"] = int((idx // 25 == target // 25).sum())
        out["address"]["grid_second"] = int((idx % 25 == target % 25).sum())
        # Check a frozen exact lexical baseline. IDs are observable in all prompts.
        out["address"]["string_lookup"] = len(set(keys))
        out["address"]["grid_output"] = [
            int((one(R, gr + 16 * (gy @ (gridf @ (V @ H)[y]))) == trueids[y]).sum())
            for y in labels
        ]
    if pilot:
        for name, vs, reg, protect in [
            ("ridge", [z], 0.1, 0),
            ("multi", zs, 0.1, 0),
            ("protect", zs, 0.1, 1),
            ("strong", zs, 0.1, 100),
            ("single", [z], 0.1, 100),
        ]:
            evaluate(name, learn(vs, reg, protect) @ dual, V @ H, [4, 16])
    out["seconds"] = time.time() - t
    return out


@app.local_entrypoint()
def main(pilot: bool = False):
    a = json.loads(Path("../fresh_Qwen.json").read_text())
    jobs = (
        [(0, 1), (1, 0)] if pilot else [(0, 1), (1, 0), (2, 1), (1, 2), (0, 2), (2, 0)]
    )
    for data in run.starmap(
        [
            (i, j, {k: a[k] for k in ("keys", "answers", "anchors")}, pilot)
            for i, j in jobs
        ],
        order_outputs=False,
    ):
        i, j = data["direction"]
        Path(f"{'pilot' if pilot else 'test'}_{i}{j}.json").write_text(json.dumps(data))

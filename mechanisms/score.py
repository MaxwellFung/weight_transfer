from test import *
import itertools


def evaluate(p, split):
    X, Y, (h, k), c = load(*p, split)
    data = np.load("final" + p + ".npz")
    sc = data["S"]
    s = sc[0]
    S = norm(X) @ norm(Y).T
    a, b = choose(s)
    assert len(a) == 20
    rng = np.random.default_rng(3901)

    def stats(a, b, sim=S):
        m = sim[np.ix_(a, b)]
        return [np.diag(m).mean(), (m.sum() - np.trace(m)) / 380]

    def perm(a, b):
        M = S[np.ix_(a, b)]
        null = M[np.arange(20), rng.random((20000, 20)).argsort(1)].mean(1)
        return (1 + (null >= np.diag(M).mean()).sum()) / 20001

    def hit(a, b, sim=S):
        return (np.mean(sim[:, b].argmax(0) == a) + np.mean(sim[a].argmax(1) == b)) / 2

    out = dict(
        n=len(c),
        matched=stats(a, b),
        p=perm(a, b),
        layer=summary(a, b, S, h, k).tolist(),
        global_hit=hit(a, b),
        global_null=0.5 * (1 / len(X) + 1 / len(Y)),
        layer_null=0.5 * (1 / h + 1 / k),
    )
    out["heads"] = [
        [
            int(i),
            int(j),
            float(s[i, j]),
            float(S[i, j]),
            int((S[i, :] > S[i, j]).sum() + 1),
            int((S[:, j] > S[i, j]).sum() + 1),
        ]
        for i, j in zip(a, b)
    ]
    out["vocab"] = [sc[2, a, b].mean(), stats(a, b, sc[2])[1]]
    for key, v in zip(
        ["gram_removed", "heldout", "input_output", "broken", "permuted"],
        [*sc[1:5], data["sh"]],
    ):
        i, j = choose(v)
        out[key] = stats(i, j)
    z, w = choose(-s)
    out["opposite"] = stats(z, w)
    out["across_all"] = np.corrcoef(s.ravel(), S.ravel())[0, 1]
    x, y = data["x"], data["y"]
    for i, key in enumerate(["copy", "gram", "magnitude", "weightnorm"]):
        out[key] = stats(a[np.argsort(x[a, i])], b[np.argsort(y[b, i])])
    out["depth"] = stats(a[np.argsort(a)], b[np.argsort(b)])
    # Head-selection curve, greedy over all remaining partners
    rows, cols = np.argsort(-s.ravel()).astype("int64").__divmod__(s.shape[1])
    seen = set()
    seen2 = set()
    l = []
    for i, j in zip(rows, cols):
        if i in seen or j in seen2:
            continue
        seen.add(i)
        seen2.add(j)
        l.append([S[i, j], float(S[i].argmax() == j), float(S[:, j].argmax() == i)])
    out["tail"] = [
        np.mean(np.array(l)[u:v], 0).tolist()
        for u, v in [(0, 20), (20, 100), (100, None)]
    ]
    Z = []
    for d, n in [(X, h), (Y, k)]:
        w = d.reshape(-1, n, len(c))
        w = w - w.mean(1, keepdims=True)
        z = w.reshape(d.shape)
        Z.append(
            norm(z.clip(-4 * z.std(1, keepdims=True), 4 * z.std(1, keepdims=True)))
        )
    out["robust"] = stats(a, b, Z[0] @ Z[1].T)
    docs = json.load(open("sh.json" if split == 99 else "text.json"))
    if split != 99:
        docs = docs[48 * split : 48 * (split + 1)]
    ix = [
        i
        for i, (n, u, v) in enumerate(c)
        if docs[n][u:v].strip().isalpha()
        and docs[n][u:v].lower().strip() not in docs[n][:u].lower()
    ]
    out["novelwords"] = stats(
        np.arange(20), np.arange(20), norm(X[a][:, ix]) @ norm(Y[b][:, ix]).T
    )
    out["nnovel"] = len(ix)
    # paired paragraph bootstrap using sufficient statistics
    grp = np.array([n for n, u, v in c])
    XX, YY = X[a].astype(float), Y[b].astype(float)
    parts = []
    for n in range(48):
        x0 = XX[:, grp == n]
        y0 = YY[:, grp == n]
        parts.append(
            np.r_[
                x0.shape[1],
                x0.sum(1),
                y0.sum(1),
                (x0 * x0).sum(1),
                (y0 * y0).sum(1),
                (x0 @ y0.T).ravel(),
            ]
        )
    draw = np.random.default_rng(2026).multinomial(
        48, np.ones(48) / 48, 2000
    ) @ np.array(parts)
    xx, yy, x2, y2 = np.split(draw[:, 1:81], 4, axis=1)
    cnt = draw[:, 0:1]
    cov = draw[:, 81:].reshape(-1, 20, 20) - (xx / cnt)[:, :, None] * yy[:, None, :]
    r = cov / np.sqrt((x2 - xx**2 / cnt)[:, :, None] * (y2 - yy**2 / cnt)[:, None, :])
    tr = r.trace(axis1=1, axis2=2)
    dif = tr / 20 - (r.sum((1, 2)) - tr) / 380
    out["ci"] = np.quantile(dif, [0.025, 0.975]).tolist()
    return out, dif


if __name__ == "__main__":
    out = {}
    for s in [5, 99, 8]:
        diffs = []
        for f in sorted(glob.glob("final*.npz")):
            p = f[5:7]
            try:
                r, ds = evaluate(p, s)
            except FileNotFoundError:
                continue
            out[f"{s}-{p}"] = r
            diffs.append(ds)
            print(
                s,
                p,
                *np.round(
                    [
                        *r["matched"],
                        r["p"],
                        r["global_hit"],
                        r["layer"][2],
                        r["gram_removed"][0],
                        r["novelwords"][0],
                        r["opposite"][0],
                    ],
                    4,
                ),
            )
        if diffs:
            print("CI", np.quantile(np.mean(diffs, 0), [0.025, 0.975]))
    json.dump(out, open("score.json", "w"), indent=2, default=float)

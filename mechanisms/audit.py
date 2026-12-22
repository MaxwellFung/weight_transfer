from test import *

rng = np.random.default_rng(776)


def evaluate(p, split):
    X, Y, (h, k), c = load(*p, split)
    S = norm(X) @ norm(Y).T
    data = np.load("ctrl" + p + ".npz")
    sc = data["S"]
    a, b = choose(sc[2])

    def detail(a, b):
        M = S[np.ix_(a, b)]
        true = np.trace(M) / len(a)
        r = np.arange(len(a))
        null = M[r, rng.random((10000, len(a))).argsort(1)].mean(1)
        ranks = [np.mean(M.argmax(1) == r), np.mean(M.argmax(0) == r)]
        return [
            true,
            (M.sum() - M.trace()) / (M.size - len(a)),
            np.mean(ranks),
            (1 + (null >= true).sum()) / 10001,
        ]

    out = {
        "n": len(c),
        "selected": detail(a, b),
        "layer": summary(a, b, S, h, k).tolist(),
        "global": float(
            (np.mean(S[a].argmax(1) == b) + np.mean(S[:, b].argmax(0) == a)) / 2
        ),
    }
    for key, s in zip(
        ["raw", "residual", "UU", "EE", "broken", "permuted"], [*sc, data["sh"]]
    ):
        i, j = choose(s)
        out[key] = summary(i, j, S, h, k).tolist()
    if "3" not in p:
        ms = json.load(open("0" + p + ".json"))["matches"]
        for key in ["ov", "qk"]:
            m = ms[key][:20]
            i, j = map(
                np.array, zip(*[(x * h + y, z * k + w) for (x, y), (z, w), _ in m])
            )
            out[key] = summary(i, j, S, h, k).tolist()
            if key == "ov":
                out["overlap"] = len(set(zip(a, b)) & set(zip(i, j)))
    x, y = data["x"], data["y"]
    # Re-pair selected heads by generic copy strength alone
    out["copy"] = summary(
        a[np.argsort(x[a, 0])], b[np.argsort(y[b, 0])], S, h, k
    ).tolist()
    # Partial out shared layer change, clip largest deviations
    Z = []
    for d, n in [(X, h), (Y, k)]:
        w = d.reshape(-1, n, len(c))
        w = w - w.mean(1, keepdims=True)
        z = w.reshape(d.shape)
        Z.append(
            norm(z.clip(-4 * z.std(1, keepdims=True), 4 * z.std(1, keepdims=True)))
        )
    out["robust"] = summary(a, b, Z[0] @ Z[1].T, h, k).tolist()
    return out


if __name__ == "__main__":
    out = {}
    for s in [1, 99]:
        for f in sorted(glob.glob("ctrl*.npz")):
            p = f[4:6]
            try:
                r = evaluate(p, s)
            except FileNotFoundError:
                continue
            out[f"{s}-{p}"] = r
            print(
                s,
                p,
                *np.round(r["selected"], 4),
                round(r["global"], 3),
                *[
                    round(r[key][0], 3)
                    for key in [
                        "copy",
                        "residual",
                        "UU",
                        "broken",
                        "permuted",
                        "robust",
                    ]
                ],
                r.get("overlap", "-"),
            )
    json.dump(out, open("audit.json", "w"), indent=2, default=float)

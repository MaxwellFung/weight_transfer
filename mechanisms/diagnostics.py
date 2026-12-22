from test import *


def diagnostic(p):
    X, Y, (h, k), c = load(*p, 5)
    S = norm(X) @ norm(Y).T
    data = np.load("final" + p + ".npz")
    sc = data["S"][0]
    a, b = choose(sc)

    def compare(i, j):
        m = S[np.ix_(i, j)]
        return [np.diag(m).mean(), (m.sum() - np.trace(m)) / 380]

    results = {}
    for key, s in zip(
        ["V", "O", "roll", "no_norm", "sym", "skew"],
        np.load("factors" + p + ".npz")["S"],
    ):
        results[key] = compare(*choose(s))
    m = S[np.ix_(a, b)]
    results["hit20"] = (
        np.mean(m.argmax(0) == np.arange(20)) + np.mean(m.argmax(1) == np.arange(20))
    ) / 2
    results["conditional_global"] = (
        np.isin(S[a].argmax(1), b).mean() + np.isin(S[:, b].argmax(0), a).mean()
    ) / 40
    # Matched neighbor swaps within the same pool, paired by copy strength
    x, y = data["x"], data["y"]
    for i, key in enumerate(["copy", "gram", "magnitude", "norm"]):
        jj = np.argsort(x[a, i])
        kk = np.argsort(y[b, i])
        results[key + "_neighbor"] = (
            S[a[jj], b[jj.reshape(-1, 2)[:, ::-1].ravel()]].mean()
            + S[a[kk], b[kk.reshape(-1, 2)[:, ::-1].ravel()]].mean()
        ) / 2
    results["same_sign"] = np.mean(np.diag(m) > 0)
    if "5" not in p:
        u, v, _, _ = load(*p, 1)
        criterion = norm(u) @ norm(v).T
        results["dev_deletion"] = compare(*choose(criterion))
        results["dev_weight"] = compare(a, b)
    i, j = choose(sc, 100)
    results["late"] = [np.mean(a / len(X)), np.mean(b / len(Y))]
    return results


if __name__ == "__main__":
    r = {f[5:7]: diagnostic(f[5:7]) for f in sorted(glob.glob("final*.npz"))}
    for k in r["01"]:
        print(k, np.round(np.mean([x[k] for x in r.values() if k in x], 0), 5))
    json.dump(r, open("diagnostics.json", "w"), indent=2, default=float)

import json, numpy as np, sys


def load(a, b, split=0):
    data = [np.load(f"effects{i}_{split}.npz") for i in (a, b)]
    dc = [
        {
            (n, u, v): n * 64 + j
            for n, row in enumerate(d["offs"])
            for j, (u, v) in enumerate(row)
            if j >= 4
        }
        for d in data
    ]
    common = sorted(dc[0].keys() & dc[1].keys())
    X, Y = [d["delta"][:, [di[c] for c in common]] for d, di in zip(data, dc)]
    return X, Y, [int(d["H"]) for d in data], common


def norm(x):
    y = x - x.mean(-1, keepdims=True)
    return y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)


if __name__ == "__main__":
    for pair in sys.argv[1:]:
        q = json.load(open("0" + pair + ".json"))
        try:
            X, Y, (h, k), C = load(*pair)
            S = norm(X) @ norm(Y).T
        except FileNotFoundError:
            S = None
        for key, ms in q["matches"].items():
            print(
                pair, key, "test", np.round(np.mean([w for _, _, w in ms[:20]], 0), 4)
            )
            if S is None:
                print(ms[0])
                continue
            rows = []
            for (a, b), (c, d), w in ms:
                i = a * h + b
                j = c * k + d
                x = S[i, c * k : c * k + k]
                rows.append([S[i, j], x.mean(), (x > S[i, j]).sum() + 1])
            print(
                "causal",
                len(C),
                np.round(np.mean(rows[:20], 0), 4),
                np.round(np.mean(rows, 0), 4),
                np.round(np.array(rows)[:3], 3),
            )

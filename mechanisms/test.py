from check import *
import glob


def choose(s, n=20):
    a = []
    b = []
    for i in np.argsort(-s.ravel())[:3000]:
        x, y = divmod(int(i), s.shape[1])
        if x in a or y in b:
            continue
        a.append(x)
        b.append(y)
        if len(a) == n:
            break
    return np.array(a), np.array(b)


def summary(A, B, S, h, k):
    R = S[A[:, None] // h * h + np.arange(h), B[:, None]]
    T = S[A[:, None], B[:, None] // k * k + np.arange(k)]
    y = S[A, B]
    return np.round(
        [
            y.mean(),
            (R.mean() + T.mean()) / 2,
            (np.mean(R.argmax(1) == A % h) + np.mean(T.argmax(1) == B % k)) / 2,
        ],
        4,
    )


def work(p, split=1):
    X, Y, (h, k), c = load(*p, split)
    S = norm(X) @ norm(Y).T
    data = np.load("ctrl" + p + ".npz")
    x, y = data["x"], data["y"]
    sc = data["S"]
    print(p, "base resid UU EE broken shuffled")
    for s in [*sc, data["sh"]]:
        a, b = choose(s)
        print(*summary(a, b, S, h, k), end=" | ")
    print()
    a, b = choose(sc[0])
    print("copy", np.round(np.stack((x[a, 0], y[b, 0]), 1)[:6].T, 1))


if __name__ == "__main__":
    for f in sorted(glob.glob("ctrl*.npz")):
        try:
            work(f[4:6])
        except FileNotFoundError:
            pass

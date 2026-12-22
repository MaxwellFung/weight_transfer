from test import *
import itertools


def work(p):
    ds = [np.load(f"task{i}.npz") for i in p]
    labels = ds[0]["labels"]
    tags = sorted(set(labels))
    X, Y = [d["delta"] for d in ds]
    a, b = choose(np.load(f"final{p}.npz")["S"][0])
    result = {}

    def compare(x, y):
        m = norm(x[a]) @ norm(y[b]).T
        return [np.diag(m).mean(), (m.sum() - m.trace()) / 380]

    result["all"] = compare(X, Y)

    def avg(x):
        return np.stack([x[:, labels == tag].mean(1) for tag in tags], 1)

    result["task_means"] = compare(avg(X), avg(Y))
    for tag in tags:
        result[tag] = compare(X[:, labels == tag], Y[:, labels == tag])
    return result


if __name__ == "__main__":
    rs = {}
    for f in sorted(glob.glob("task?.npz")):
        d = np.load(f)
        print(
            f,
            {
                tag: round(float(np.mean(d["base"][d["labels"] == tag] > 0)), 2)
                for tag in sorted(set(d["labels"]))
            },
        )
    for f in sorted(glob.glob("final*.npz")):
        p = f[5:7]
        try:
            rs[p] = work(p)
        except FileNotFoundError:
            pass
    if rs:
        for k in rs["01"]:
            print(k, np.mean([r[k] for r in rs.values()], 0))
        json.dump(rs, open("taskresults.json", "w"), default=float, indent=2)

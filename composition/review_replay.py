"""Greedy text pipeline, matched midpoint probe, causal swaps and preservation."""


def replay_reader(env):
    import torch as t
    import torch.nn.functional as F
    import time

    toks, models, L, cuts, prose, before, prior = (
        env[k] for k in ("toks", "models", "L", "cuts", "prose", "before", "prior")
    )
    native, logits, project, maps, data, decode, solve, prompt, chunks = (
        env[k]
        for k in (
            "native",
            "logits",
            "project",
            "maps",
            "data",
            "decode",
            "solve",
            "prompt",
            "chunks",
        )
    )
    colors, syms, ops, pairs = (env[k] for k in ("colors", "syms", "ops", "evalpairs"))
    digitids = [
        [tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)]
        for tok in toks
    ]
    idx = t.tensor(digitids[0], device="cuda")

    def positions(x, at):
        mask = t.isin(x, idx) & (
            t.arange(x.size(1), device="cuda")[None, :] <= at[:, 0:1]
        )
        assert (mask.sum(1) == 4).all()
        return mask

    def greedy(qs, j, method, n=5):
        seq = [[] for _ in qs]
        alive = list(range(len(seq)))
        for _ in range(n):
            survivors = []
            for start in range(0, len(alive), 32):
                batch = alive[start : start + 32]
                texts = [qs[i] + "".join(str(v) for v in seq[i]) for i in batch]
                enc = toks[j](
                    texts, add_special_tokens=False, padding=True, return_tensors="pt"
                )
                h = native(j, enc.input_ids.cuda())
                a = enc.attention_mask.sum(1, keepdim=True).cuda() - 1
                k = 1 if method else j
                if method:
                    h = project(h, maps[method])
                p = logits(k, h, a)[:, 0].argmax(-1).tolist()
                for i, v in zip(batch, p):
                    if v == toks[k].eos_token_id:
                        continue
                    if v not in digitids[k]:
                        seq[i].append(-1)
                        continue
                    seq[i].append(digitids[k].index(v))
                    survivors.append(i)
            alive = survivors
        return seq

    def nll(j):
        # Same examples and positions, scored against each model's own tokenizer.
        summed = 0.0
        count = 0
        for txt in prose[1000:1064]:
            x = toks[j](
                txt,
                add_special_tokens=False,
                truncation=True,
                max_length=48,
                return_tensors="pt",
            ).input_ids.cuda()
            if x.size(1) < 2:
                continue
            h = native(j, x)
            p = logits(j, h, t.arange(x.size(1) - 1, device="cuda")[None, :])
            summed += float(F.cross_entropy(p[0], x[0, 1:], reduction="sum"))
            count += x.size(1) - 1
        return [summed, count]

    with t.no_grad():
        out = {"nll": []}
        for j, ref, start in [(0, before, 0), (1, prior, cuts[1])]:
            trained = L[j][start : start + len(ref)]
            after = nll(j)
            for i, v in enumerate(ref):
                L[j][start + i] = v
            base = nll(j)
            for i, v in enumerate(trained):
                L[j][start + i] = v
            out["nll"].append([base, after])
        x, y, at = (env[k] for k in ("x0", "y0", "at0"))
        features = F.normalize(chunks(0, x)[positions(x, at)].float(), dim=1)
        target = (env["xclean"][positions(x, at)][:, None] == idx).long().argmax(1)
        gram = features.T @ features
        gram.diagonal().add_(0.01)
        w = t.linalg.solve(gram, features.T @ F.one_hot(target, 10).float())
        hx, hat, held = env["hx"], env["hat"], env["held"]
        pr = (
            (F.normalize(chunks(0, hx)[positions(hx, hat)].float(), dim=1) @ w)
            .argmax(1)
            .reshape(-1, 4)
        )
        out["probe"] = [
            "".join(map(str, v)) == s for v, (_, s) in zip(pr.tolist(), held)
        ]
        t.cuda.synchronize()
        start = time.perf_counter()
        printed = greedy([q for q, _ in held], 0, None)
        out["printed"] = printed
        # A missing stop after four digits must fail the explicit protocol.
        out["list"] = ["".join(map(str, v)) == s for v, (_, s) in zip(printed, held)]

        out["reader_s"] = time.perf_counter() - start
        out["formats"] = []
        for fmt in (0, 1):
            qq = []
            alt = []
            yy = []
            counter = []
            text = []
            valid = []
            goldtext = []
            for r in range(4):
                for pi, (a, b) in enumerate(pairs):
                    for c, col in enumerate(colors):
                        u, v = decode(a, c), decode(b, c)
                        make = lambda colour, aa, bb: prompt(
                            colour, aa, bb, syms[ops.index(r)], fmt
                        )
                        qq.append(make(col, a, b))
                        alt.append(make(colors[1 - c], a, b))
                        goldtext.append(make(col, u, v))
                        value = printed[2 * pi + c]
                        ok = len(value) == 4 and min(value) >= 0
                        valid.append(ok)
                        digits = "".join(map(str, value)) if ok else "1111"
                        text.append(make(col, digits[:2], digits[2:]))
                        yy.append(solve(u, v, r))
                        patched = int(str(decode(a, 1 - c))[0] + str(u)[1])
                        counter.append(solve(patched, v, r))
            scores = {}
            for k, q, method, j in [
                ("text", text, None, 1),
                ("gold", goldtext, None, 1),
                ("rotation", qq, "rotation", 0),
                ("template", qq, "template", 0),
            ]:
                t.cuda.synchronize()
                start = time.perf_counter()
                seq = greedy(q, j, method)
                scores[k] = [
                    "".join(map(str, v)) == s and (valid[i] if k == "text" else True)
                    for i, (v, s) in enumerate(zip(seq, yy))
                ]
                scores[k + "_s"] = time.perf_counter() - start
            for k in ("sham", "one_digit", "shuffled"):
                x, _, at, _ = data(0, qq, counter)
                xa, _, _, _ = data(0, alt, counter)
                _, goal, _, _ = data(1, qq, counter)
                exact = []
                for i in range(0, len(x), 32):
                    z = native(0, x[i : i + 32])
                    za = native(0, xa[i : i + 32])
                    m = positions(x[i : i + 32], at[i : i + 32])
                    p = m.long().argmax(1)
                    rows = t.arange(len(p), device="cuda")
                    if k == "one_digit":
                        z[rows, p] = za[rows, p]
                    if k == "shuffled":
                        z[rows, p] = za[rows, p].roll(7, 0)
                    pred = logits(
                        1, project(z, maps["rotation"]), at[i : i + 32]
                    ).argmax(-1)
                    y = goal[i : i + 32]
                    exact.extend(((pred == y) | (y < 0)).all(1).tolist())
                scores[k] = exact
            scores["distinct"] = [a != b for a, b in zip(yy, counter)]
            out["formats"].append(scores)
        return out

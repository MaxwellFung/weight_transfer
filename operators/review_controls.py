"""Fit reader controls, holding the answerer and maps fixed."""


def controls(env):
    import copy
    import hashlib
    import random
    import re
    import time
    import torch as t
    import torch.nn.functional as F

    review, seed, out, toks, maps, L, cuts = (
        env[k] for k in ("review", "seed", "out", "toks", "maps", "L", "cuts")
    )
    ids, data, native, chunks, project, logits, trainable, step = (
        env[k]
        for k in (
            "ids",
            "data",
            "native",
            "chunks",
            "project",
            "logits",
            "trainable",
            "step",
        )
    )
    aa, bb, before, prompt, solve, decode, colors, syms, ops, pairs = (
        env[k]
        for k in (
            "aa",
            "bb",
            "before",
            "prompt",
            "solve",
            "decode",
            "colors",
            "syms",
            "ops",
            "evalpairs",
        )
    )

    def digest(layers):
        h = hashlib.sha256()
        for p in layers.parameters():
            h.update(p.detach().cpu().contiguous().view(t.uint8).numpy().tobytes())
        return h.hexdigest()

    out.update(
        review=review,
        reader_hash={},
        answerer_hash=digest(L[1][cuts[1] : cuts[1] + 2]),
        arms={},
    )
    from pathlib import Path

    cache = Path("/platos-data/handoff-review-grid-v1")
    if review["mode"] == "grid":
        from confirm import vol

        vol.reload()
    if review["mode"] == "save":
        cache.mkdir(exist_ok=True)
        pack = dict(
            weights=L[1][cuts[1] : cuts[1] + 2].state_dict(),
            ops=ops,
            maps={k: maps[k] for k in ("rotation", "template", "prose_rotation")},
        )
        t.save(pack, cache / f"{seed}.pt")
        from confirm import vol

        vol.commit()
        return dict(seed=seed)
    digit_ids = t.tensor(
        [toks[0].encode(str(i), add_special_tokens=False)[0] for i in range(10)],
        device="cuda",
    )
    number = lambda txt: "".join(re.findall("[0-9]", txt))
    for i in range(3):
        L[0][i] = copy.deepcopy(before[i])
    prompts = [q[:-4] for q in aa]
    answers = [number(q[:-4]) for q in bb]
    x, y, at, _ = data(0, prompts, answers)
    clean, _, _, _ = data(0, [q[:-4] for q in bb], answers)
    with t.no_grad():
        target = chunks(0, clean)

    def pos(x, at):
        mask = t.isin(x, digit_ids) & (
            t.arange(x.size(1), device="cuda")[None, :] <= at[:, 0:1]
        )
        assert (mask.sum(1) == 4).all()
        return mask

    def labels(x):
        return (x[..., None] == digit_ids).long().argmax(-1)

    held = [
        (f"{col}: List {a} and {b}.\nAnswer:\n", str(decode(a, c)) + str(decode(b, c)))
        for a, b in pairs
        for c, col in enumerate(colors)
    ]
    hx, hy, hat, _ = data(0, *zip(*held))
    gold = t.tensor([[int(v) for v in s] for _, s in held], device="cuda")
    evals = []
    for fmt in (0, 1):
        qq = []
        plain = []
        results = []
        for r in range(4):
            for a, b in pairs:
                for c, col in enumerate(colors):
                    u, v = decode(a, c), decode(b, c)
                    qq.append(prompt(col, a, b, syms[ops.index(r)], fmt))
                    plain.append(prompt(col, u, v, syms[ops.index(r)], fmt))
                    results.append(solve(u, v, r))
        evals.append((qq, plain, results))

    @t.no_grad()
    def predict(h, at, j=1):
        return t.cat(
            [logits(j, v, a).argmax(-1) for v, a in zip(h.split(32), at.split(32))]
        )

    def score(p, y):
        return ((p == y) | (y < 0)).all(1).tolist()

    def native_text(txt, ans):
        v, y, a, _ = data(1, txt, ans)
        return score(predict(chunks(1, v), a), y)

    @t.no_grad()
    def free(qs, ans, bridge):
        alive = list(range(len(qs)))
        exact = [False] * len(qs)
        for n in range(5):
            ns = []
            for start in range(0, len(alive), 48):
                batch = alive[start : start + 48]
                tok = toks[0](
                    [qs[i] + ans[i][:n] for i in batch],
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                )
                a = tok.attention_mask.sum(1, keepdim=True).cuda() - 1
                pred = (
                    predict(project(chunks(0, tok.input_ids.cuda()), maps[bridge]), a)
                    .flatten()
                    .tolist()
                )
                for idx, v in zip(batch, pred):
                    if n == len(ans[idx]):
                        exact[idx] = v == toks[1].eos_token_id
                    elif toks[1].decode([v]) == ans[idx][n]:
                        ns.append(idx)
            alive = ns
        return exact

    with t.no_grad():
        out["ceilings"] = []
        for qq, plain, ans in evals:
            v, _, a, _ = data(0, plain, ans)
            _, yy, _, _ = data(1, plain, ans)
            h = chunks(0, v)
            out["ceilings"].append(
                dict(
                    native=native_text(plain, ans),
                    **{
                        k: score(predict(project(h, maps[k]), a), yy)
                        for k in (
                            "rotation",
                            "prose_rotation",
                            "generic_rotation",
                            "template",
                        )
                    },
                )
            )
    mode = review["mode"]
    arms = {
        "grid": ["output", "canonical"],
        "stress": ["output", "canonical"],
        "main": ["output", "canonical"],
        "cross": ["output", "canonical"],
        "aux": ["private", "permuted", "scrambled"],
        "mask": ["10pct", "50pct", "operands", "prefix", "uniform", "long_output"],
    }[mode]
    gen = t.Generator(device="cuda").manual_seed(902)
    permutation = t.randperm(target.size(-1), device="cuda", generator=gen)
    scramble = t.randperm(len(x), device="cuda", generator=gen)
    order = t.randperm(len(x), device="cuda", generator=gen).argsort()
    for arm in arms:
        for i in range(3):
            L[0][i] = copy.deepcopy(before[i])
        b, opt = trainable(0, 0, 3)
        fit_seed = review.get("fit_seed", seed)
        t.manual_seed(fit_seed + 10000)
        head = t.nn.Linear(target.size(-1), 10).cuda()
        if arm == "private":
            opt.add_param_group({"params": head.parameters()})
        t.manual_seed(fit_seed)
        start = time.time()
        for _ in range(250 if arm == "long_output" else 200):
            ix = t.randint(len(x), (32,), device="cuda")
            with t.autocast("cuda", dtype=t.bfloat16):
                h = native(0, x[ix])
                loss = F.cross_entropy(
                    logits(0, h, at[ix]).flatten(0, 1), y[ix].flatten()
                )
                if arm == "private":
                    mask = pos(x[ix], at[ix])
                    loss = loss + F.cross_entropy(
                        head(h[mask]).float(), labels(clean[ix][mask])
                    )
                elif arm not in ("output", "long_output"):
                    goal = target[scramble[ix] if arm == "scrambled" else ix].float()
                    if arm == "permuted":
                        goal = goal[..., permutation]
                    dist = (h.float() - goal).square().sum(-1) / goal.square().sum(
                        -1
                    ).clamp_min(1e-6)
                    weight = 1 + 4 * (x[ix] != clean[ix]).float()
                    if arm == "uniform":
                        weight = t.ones_like(weight)
                    if arm == "prefix":
                        weight *= (
                            t.arange(x.size(1), device="cuda")[None, :] <= at[ix, 0:1]
                        )
                    if arm == "operands":
                        weight *= pos(x[ix], at[ix])
                    if arm in ("10pct", "50pct"):
                        weight *= (
                            order[ix] < len(x) * (0.1 if arm == "10pct" else 0.5)
                        )[:, None]
                    loss = loss + 10 * (weight * dist).mean()
            step(loss, b, opt)
        t.cuda.synchronize()
        res = dict(seconds=time.time() - start, formats=[])
        b.requires_grad_(False).bfloat16()
        del opt
        out["reader_hash"][arm] = digest(b)
        with t.no_grad():
            v = chunks(0, hx)
            p = predict(v, hat, 0)
            res["list"] = score(p, hy)
            # Fit a supervised readout on reader-training lists and evaluate unseen lists.
            h = chunks(0, x)
            features = h[pos(x, at)].float()
            features = F.normalize(features, dim=-1)
            gram = features.T @ features
            gram.diagonal().add_(0.01)
            w = t.linalg.solve(
                gram, features.T @ F.one_hot(labels(clean[pos(x, at)]), 10).float()
            )
            mid = (
                (F.normalize(v[pos(hx, hat)].float(), dim=-1) @ w)
                .argmax(-1)
                .reshape(-1, 4)
            )
            res["probe"] = (mid == gold).all(1).tolist()
            for fmt, (qq, plain, ans) in enumerate(evals):
                enc, _, a, _ = data(0, qq, ans)
                _, yy, _, _ = data(1, qq, ans)
                states = chunks(0, enc)
                scores = {}
                for k in ("template", "rotation", "prose_rotation", "generic_rotation"):
                    pp = predict(project(states, maps[k]), a)
                    scores[k] = score(pp, yy)
                    if k == "rotation":
                        scores["digits"] = (
                            ((pp == yy) | (yy < 0) | (yy == toks[1].eos_token_id))
                            .all(1)
                            .tolist()
                        )
                if fmt == 0 and mode == "main":
                    scores["greedy"] = free(qq, ans, "rotation")

                res["formats"].append(scores)
            if mode == "grid":
                res["grid"] = {}
                for partner in (2401, 2417, 2441):
                    pack = t.load(cache / f"{partner}.pt", weights_only=True)
                    L[1][cuts[1] : cuts[1] + 2].load_state_dict(pack["weights"])
                    rulebook = pack["ops"]
                    answerer_digest = digest(L[1][cuts[1] : cuts[1] + 2])
                    fixed = t.load(cache / "2401.pt", weights_only=True)["maps"]
                    out.setdefault(
                        "fixed_map_hashes",
                        {k: env["digest"](m) for k, m in fixed.items()},
                    )
                    cell = dict(hash=answerer_digest)
                    for fmt in (0, 1):
                        qq = [
                            prompt(col, a, b, syms[rulebook.index(r)], fmt)
                            for r in range(4)
                            for a, b in pairs
                            for col in colors
                        ]
                        ans = evals[fmt][2]
                        xev, _, atg, _ = data(0, qq, ans)
                        _, yy, _, _ = data(1, qq, ans)
                        h = chunks(0, xev)
                        cell[str(fmt)] = {
                            k: score(predict(project(h, m), atg), yy)
                            for k, m in fixed.items()
                        }
                    res["grid"][partner] = cell
                own = t.load(cache / f"{seed}.pt", weights_only=True)
                L[1][cuts[1] : cuts[1] + 2].load_state_dict(own["weights"])
            if mode == "stress":
                rng = random.Random(61244)
                res["lengths"] = {}
                for ndigits in (1, 2, 3):
                    coded = []
                    decoded = []
                    answers = []
                    lists = []
                    decoded_lists = []
                    for _ in range(64):
                        draw = lambda: int("".join(rng.choices("123456789", k=ndigits)))
                        a, b = draw(), draw()
                        while b == a:
                            b = draw()
                        for c, col in enumerate(colors):
                            u, v = decode(a, c), decode(b, c)
                            lists.append(f"{col}: List {a} and {b}.\nAnswer:\n")
                            decoded_lists.append(str(u) + str(v))
                            for rr, ans in enumerate(
                                (
                                    str(v) + str(u),
                                    "".join(i + j for i, j in zip(str(u), str(v))),
                                    str(u + v),
                                    str(abs(u - v)),
                                )
                            ):
                                op = syms[ops.index(rr)]
                                coded.append(prompt(col, a, b, op, 0))
                                decoded.append(prompt(col, u, v, op, 0))
                                answers.append(ans)

                    def exact(qs, ys, route):
                        j = int(route == "native")
                        alive = list(range(len(qs)))
                        ok = [False] * len(qs)
                        for n in range(max(map(len, ys)) + 1):
                            keep = []
                            for k in range(0, len(alive), 48):
                                batch = alive[k : k + 48]
                                tk = toks[j](
                                    [qs[i] + ys[i][:n] for i in batch],
                                    padding=True,
                                    add_special_tokens=False,
                                    return_tensors="pt",
                                )
                                z = chunks(j, tk.input_ids.cuda())
                                if route == "graft":
                                    z = project(z, maps["rotation"])
                                pred = (
                                    predict(
                                        z,
                                        tk.attention_mask.sum(1, keepdim=True).cuda()
                                        - 1,
                                        0 if route == "reader" else 1,
                                    )
                                    .flatten()
                                    .tolist()
                                )
                                tok = toks[0 if route == "reader" else 1]
                                for i, num in zip(batch, pred):
                                    if n == len(ys[i]):
                                        ok[i] = num == tok.eos_token_id
                                    elif tok.decode([num]) == ys[i][n]:
                                        keep.append(i)
                            alive = keep
                        return ok

                    res["lengths"][ndigits] = dict(
                        reader=exact(lists, decoded_lists, "reader"),
                        graft=exact(coded, answers, "graft"),
                        native=exact(decoded, answers, "native"),
                    )
        out["arms"][arm] = res
        print(
            review["key"],
            arm,
            sum(res["probe"]),
            sum(res["formats"][0]["rotation"]),
            flush=True,
        )
    return out

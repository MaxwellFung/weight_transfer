"""Vary when a truthful copy of the right operand becomes available."""


def order_trial(env):
    import hashlib
    import itertools
    import random
    import torch as t
    import torch.nn.functional as F
    import copy
    from scaled_rotation import fit_rotation

    (
        seed,
        dst,
        toks,
        states,
        maps,
        enc,
        tail,
        lower,
        upper,
        pack,
        optimizer,
        step,
        cached,
        generate,
        orig_r,
    ) = (
        env[k]
        for k in (
            "seed",
            "dst",
            "toks",
            "states",
            "maps",
            "enc",
            "tail",
            "lower",
            "upper",
            "pack",
            "optimizer",
            "step",
            "cached",
            "generate",
            "orig_r",
        )
    )

    def prompt(early, hint, noise, a, b, color, op=None):
        hint_text = f"Hint {hint}."
        note = f"Note {noise}."
        one, two = (hint_text, note) if early else (note, hint_text)
        prefix = f"{color}. {one} Left {a}. Right {b}. {two} List:"
        return prefix if op is None else prefix + f" Apply {op}. Answer:"

    ds = list(range(1, 10))
    rng = random.Random(19234)
    calibration = [
        prompt(
            bool(rng.randrange(2)),
            rng.choice(ds),
            rng.choice(ds),
            rng.choice(ds),
            rng.choice(ds),
            rng.choice(["Red", "Blue"]),
            rng.choice(["north", "south"]),
        )
        + " "
        + str(rng.randint(11, 99))
        for _ in range(1024)
    ]
    x, y = states(calibration)
    maps["order"] = fit_rotation(x, y)
    del x, y
    digest = hashlib.sha256(
        b"".join(v.cpu().numpy().tobytes() for v in maps["order"])
    ).hexdigest()
    rng = random.Random(seed)
    pairs = list(itertools.combinations(ds, 2))
    rng.shuffle(pairs)
    train = [p for a, b in pairs[10:] for p in ((a, b), (b, a))]
    held = [p for a, b in pairs[:10] for p in ((a, b), (b, a))]
    colors = rng.sample(["Red", "Blue"], 2)
    ops = rng.sample(["north", "south"], 2)

    def ordered(a, b, swap):
        return (b, a) if swap else (a, b)

    def value(a, b):
        return str(a) + str(b)

    rq = []
    cq = []
    ry = []
    aq = []
    ay = []
    for _ in range(1536):
        a, b = rng.choice(train)
        swap = rng.randrange(2)
        early = rng.randrange(2)
        noise = rng.choice(ds)
        u, v = ordered(a, b, swap)
        rq.append(prompt(early, b, noise, a, b, colors[swap]))
        cq.append(prompt(early, b, noise, u, v, colors[swap]))
        ry.append(value(u, v))
        a, b = rng.choice(train)
        op = rng.randrange(2)
        aq.append(
            prompt(
                rng.randrange(2),
                rng.choice(ds),
                rng.choice(ds),
                a,
                b,
                rng.choice(colors),
                ops[op],
            )
        )
        ay.append(value(*ordered(a, b, op)))
    rx, yt, ra = pack(0, rq, ry)
    cx, _, ca = pack(0, cq, ry)
    assert rx.shape == cx.shape and t.equal(ra, ca)
    ax, at, aa = pack(1, aq, ay)
    teacher = cached(0, cx)
    clean = cached(1, ax)
    part = tail[1].layers[:2]
    opt = optimizer(part)
    t.manual_seed(seed)
    for _ in range(200):
        ix = t.randint(len(ax), (48,), device="cuda")
        with t.autocast("cuda", dtype=t.bfloat16):
            p = upper(1, clean[ix], aa[ix])
            loss = F.cross_entropy(p.flatten(0, 1), at[ix].flatten())
        step(loss, part, opt)
    part.bfloat16().requires_grad_(False)
    del opt, clean
    cases = []
    for a, b in held:
        for swap, op in itertools.product((0, 1), repeat=2):
            for rep in range(3):
                noise, wrong = rng.sample([n for n in ds if n not in (a, b)], 2)
                cases.append((a, b, swap, op, noise, wrong))

    def inputs(early, kind):
        qs = []
        golds = []
        for a, b, swap, op, n, w in cases:
            u, v = ordered(a, b, swap)
            first, second = (u, v) if kind == "clean" else (a, b)
            qs.append(
                prompt(
                    early,
                    w if kind == "false" else b,
                    n,
                    first,
                    second,
                    colors[swap],
                    None if kind == "reader" else ops[op],
                )
            )
            golds.append(
                " " + (value(u, v) if kind == "reader" else value(*ordered(u, v, op)))
            )
        return qs, golds

    result = {}
    for early in (0, 1):
        q, g = inputs(early, "clean")
        result[f"{early}_native"] = generate(q, 1)
        for m in ("order", "prose"):
            result[f"{early}_clean_{m}"] = generate(q, 0, m)
        q, _ = inputs(early, "coded")
        result[f"{early}_base"] = generate(q, 0, "order")
    for arm in ("output", "matched"):
        for i, bl in enumerate(orig_r):
            enc[0].layers[i] = copy.deepcopy(bl)
        part = enc[0].layers[:3]
        opt = optimizer(part)
        t.manual_seed(seed)
        for _ in range(200):
            ix = t.randint(len(rx), (32,), device="cuda")
            with t.autocast("cuda", dtype=t.bfloat16):
                h = lower(0, rx[ix])
                loss = F.cross_entropy(
                    upper(0, h, ra[ix]).flatten(0, 1), yt[ix].flatten()
                )
                if arm == "matched":
                    g = teacher[ix].float()
                    loss = (
                        loss
                        + 10
                        * (
                            (h.float() - g).square().sum(-1)
                            / g.square().sum(-1).clamp_min(1e-6)
                            * (1 + 4 * (rx[ix] != cx[ix]).float())
                        ).mean()
                    )
            step(loss, part, opt)
        part.bfloat16().requires_grad_(False)
        del opt
        for early in (0, 1):
            q, _ = inputs(early, "reader")
            result[f"{early}_{arm}_reader"] = generate(q, 0)
            q, _ = inputs(early, "coded")
            for m in ("order", "prose"):
                result[f"{early}_{arm}_{m}"] = generate(q, 0, m)
            qf, _ = inputs(early, "false")
            result[f"{early}_{arm}_false"] = generate(qf, 0, "order")
            if arm == "matched":
                # Replace just the left digit's state by its state with a false hint.
                # Score the actual and the counterfactual output under teacher forcing, including stop.
                truegold = [
                    value(*ordered(*ordered(a, b, sw), op))
                    for a, b, sw, op, n, w in cases
                ]
                falsegold = [value(*ordered(w, a, op)) for a, b, sw, op, n, w in cases]
                loc = [
                    len(
                        toks[0].encode(
                            s[: s.index("Left ") + len("Left ")],
                            add_special_tokens=False,
                        )
                    )
                    for s in q
                ]
                assert all(
                    toks[0].decode([toks[0].encode(s, add_special_tokens=False)[k]])
                    == str(a)
                    for s, k, (a, *_) in zip(q, loc, cases)
                )
                for target, ys in (("true", truegold), ("counter", falsegold)):
                    x, _, at = pack(0, q, ys)
                    xf, _, atf = pack(0, qf, ys)
                    _, yy, _ = pack(1, q, ys)
                    assert t.equal(at, atf)
                    vals = []
                    with t.no_grad():
                        for start in range(0, len(x), 32):
                            h = lower(0, x[start : start + 32])
                            hf = lower(0, xf[start : start + 32])
                            positions = t.tensor(loc[start : start + 32], device="cuda")
                            rows = t.arange(len(h), device="cuda")
                            if not early:
                                assert t.equal(h[rows, positions], hf[rows, positions])
                            h[rows, positions] = hf[rows, positions]
                            w, b = maps["order"]
                            p = upper(
                                1,
                                (h.float() @ w + b).bfloat16(),
                                at[start : start + 32],
                            ).argmax(-1)
                            gold = yy[start : start + 32]
                            vals.extend(((p == gold) | (gold == -100)).all(1).tolist())
                    result[f"{early}_patch_{target}"] = vals
    return dict(
        seed=seed,
        dst=dst,
        colors=colors,
        ops=ops,
        cases=cases,
        held=held,
        results=result,
        map_digest=digest,
    )

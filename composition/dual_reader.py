"""Route separate readers' entity states to an independently trained recipient."""


def dual_trial(env):
    import random
    import hashlib
    import copy
    import torch as t
    import torch.nn.functional as F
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
    aliases = "lake rock sand dust grass cloud stone rain".split()
    people = "Alice David Mary Peter James Susan Robert Sarah".split()
    colors = "red blue pink gold gray black green brown".split()

    def prompt(a, b, end="Route:"):
        return f"From {a}. To {b}. {end}"

    cal = random.Random(88213)
    vocab = people + aliases + ["none"]
    strings = [
        prompt(
            cal.choice(vocab),
            cal.choice(vocab),
            cal.choice(["Route:", "Sender:", "Receiver:"]),
        )
        + " "
        + cal.choice(colors + people)
        for _ in range(1536)
    ]
    x, y = states(strings)
    maps["pair"] = fit_rotation(x, y)
    maps["shuffled"] = fit_rotation(x, y.roll(529, 0))
    del x, y
    hashes = {
        key: hashlib.sha256(
            b"".join(tensor.cpu().numpy().tobytes() for tensor in m)
        ).hexdigest()
        for key, m in maps.items()
    }
    rng = random.Random(seed)
    books = [rng.sample(people, 8), rng.sample(people, 8)]
    u, v, order = [rng.sample(list(range(8)), 8) for _ in range(3)]
    board = {
        (a, b): colors[order[(u[i] + v[j]) % 8]]
        for i, a in enumerate(people)
        for j, b in enumerate(people)
    }
    assert all(len({board[a, b] for b in people}) == 8 for a in people)
    assert all(len({board[a, b] for a in people}) == 8 for b in people)
    pairs = [(a, b) for a in range(8) for b in range(8)]
    # All 64 native routes are intended training facts. No recipient examples use aliases.
    native_q = [prompt(people[i], people[j]) for i, j in pairs]
    native_y = [board[people[i], people[j]] for i, j in pairs]
    ax, ay, aa = pack(1, native_q, native_y)
    z = cached(1, ax)
    part = tail[1].layers[:2]
    opt = optimizer(part)
    t.manual_seed(seed)
    for _ in range(300):
        ix = t.randint(64, (48,), device="cuda")
        with t.autocast("cuda", dtype=t.bfloat16):
            loss = F.cross_entropy(
                upper(1, z[ix], aa[ix]).flatten(0, 1), ay[ix].flatten()
            )
        step(loss, part, opt)
    part.bfloat16().requires_grad_(False)
    del opt, z
    native_output = generate(native_q, 1)
    questions = [prompt(aliases[i], aliases[j]) for i, j in pairs]
    # No route labels or downstream gradients enter either reader's training.
    fitted = []
    printed = []
    for role, book in enumerate(books):
        for i, bl in enumerate(orig_r):
            enc[0].layers[i] = copy.deepcopy(bl)
        qs = []
        clean = []
        ys = []
        for i, j in pairs:
            for end in ("Sender:", "Receiver:"):
                qs.append(prompt(aliases[i], aliases[j], end))
                clean.append(prompt(book[i], book[j], end))
                ys.append(book[i if end == "Sender:" else j])
        x, y, at = pack(0, qs, ys)
        cx, _, ca = pack(0, clean, ys)
        assert x.shape == cx.shape and t.equal(at, ca)
        teach = cached(0, cx)
        part = enc[0].layers[:3]
        opt = optimizer(part)
        t.manual_seed(seed + role)
        for _ in range(200):
            ix = t.randint(len(x), (32,), device="cuda")
            with t.autocast("cuda", dtype=t.bfloat16):
                h = lower(0, x[ix])
                goal = teach[ix].float()
                loss = (
                    F.cross_entropy(upper(0, h, at[ix]).flatten(0, 1), y[ix].flatten())
                    + 10
                    * (
                        (h.float() - goal).square().sum(-1)
                        / goal.square().sum(-1).clamp_min(1e-6)
                        * (1 + 4 * (x[ix] != cx[ix]).float())
                    ).mean()
                )
            step(loss, part, opt)
        part.bfloat16().requires_grad_(False)
        del opt, teach
        fitted.append(copy.deepcopy(part))
        printed.append(
            {
                end: [
                    (s or "").strip()
                    for s in generate(
                        [prompt(aliases[i], aliases[j], end) for i, j in pairs], 0
                    )
                ]
                for end in ("Sender:", "Receiver:")
            }
        )
    result = {}
    gold = {}
    for p, q, tag in [(0, 1, "AB"), (1, 0, "BA"), (0, 0, "AA"), (1, 1, "BB")]:
        identities = [(books[p][i], books[q][j]) for i, j in pairs]
        gold[tag] = [board[a, b] for a, b in identities]
        text = [
            prompt(a, b) for a, b in zip(printed[p]["Sender:"], printed[q]["Receiver:"])
        ]
        result[tag + "_text"] = generate(text, 1)

    def encode(j, qs):
        obj = toks[j](qs, add_special_tokens=False, padding=True, return_tensors="pt")
        return obj.input_ids.cuda(), obj.attention_mask.sum(1, keepdim=True).cuda() - 1

    # For one-token names, both tokenizer streams use identical field and next-output positions.
    def positions(j, s):
        end = s.index(".")
        first = len(toks[j].encode(s[:end], add_special_tokens=False)) - 1
        end = s.index(".", end + 1)
        second = len(toks[j].encode(s[:end], add_special_tokens=False)) - 1
        return first, second

    # Exact generation with outputs cached by prefix. Up to two predictions suffice: all
    # colors are single tokens after a space, then EOS. Keep erroneous strings for audit.
    assert all(
        len(toks[1].encode(" " + c, add_special_tokens=False)) == 1 for c in colors
    )
    shell = prompt("none", "none")
    loc = positions(1, shell)
    xs, ats = encode(0, questions)
    assert (
        all(positions(0, s) == loc for s in questions)
        and encode(1, [shell])[0].shape[1] == xs.shape[1]
    )
    l, r = loc
    route_modes = (
        "slots",
        "segments",
        "mean",
        "allA",
        "allB",
        "left_only",
        "right_only",
        "clean_slots",
    )

    def install(net):
        for i, b in enumerate(net):
            enc[0].layers[i] = b

    @t.no_grad()
    def outputs(tag, method, mode, first=None):
        pi, qi = (0, 1) if tag == "AB" else (1, 0)
        more = (
            ["" for _ in pairs]
            if first is None
            else [toks[1].decode([token]) for token in first]
        )
        # On the second step only an exact color can still pass. Use a single aligned
        # filler for other first tokens and retain their actual first-token IDs in the record.
        if first is not None:
            more = [s if s in [" " + c for c in colors] else " red" for s in more]
        raw = [s + e for s, e in zip(questions, more)]
        xx, at = encode(0, raw)
        sx, sa = encode(1, [shell + e for e in more])
        assert xx.shape == sx.shape and t.equal(at, sa)
        h = lower(1, sx)
        codes = []
        w, b = maps[method]
        for mods in fitted:
            install(mods)
            codes.append((lower(0, xx).float() @ w + b).bfloat16())
        a, z = codes[pi], codes[qi]
        if mode == "slots":
            h[:, l] = a[:, l]
            h[:, r] = z[:, r]
        elif mode == "segments":
            h[:, :r] = a[:, :r]
            h[:, r:] = z[:, r:]
        elif mode == "mean":
            h = (a + z) * 0.5
        elif mode == "allA":
            h = codes[0]
        elif mode == "allB":
            h = codes[1]
        elif mode == "left_only":
            h[:, l] = a[:, l]
        elif mode == "right_only":
            h[:, r] = z[:, r]
        else:
            native = [
                prompt(books[pi][i], books[qi][j]) + e for (i, j), e in zip(pairs, more)
            ]
            clean, cat = encode(1, native)
            assert t.equal(cat, at)
            oracle = lower(1, clean)
            h[:, l] = oracle[:, l]
            h[:, r] = oracle[:, r]
        return upper(1, h, sa)[:, 0].argmax(-1).tolist()

    for tag in ("AB", "BA"):
        for method in ("pair", "prose", "shuffled"):
            for mode in route_modes if method == "pair" else ("slots", "segments"):
                first = outputs(tag, method, mode)
                stop = outputs(tag, method, mode, first)
                result[tag + "_" + method + "_" + mode] = [
                    toks[1].decode([v]) if s == toks[1].eos_token_id else None
                    for v, s in zip(first, stop)
                ]
    return dict(
        dst=dst,
        seed=seed,
        books=books,
        pairs=pairs,
        native_y=native_y,
        native_output=native_output,
        printed=printed,
        gold=gold,
        outputs=result,
        hashes=hashes,
    )

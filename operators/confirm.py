import modal, json
from pathlib import Path

app = modal.App("midpoint-composition")
root = "/platos-data"
vol = modal.Volume.from_name("platos-key-replication")
img = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("huggingface-hub==0.36.0")
    .env({"HF_HOME": root + "/huggingface", "HF_HUB_DOWNLOAD_TIMEOUT": "120"})
    .uv_pip_install(
        "torch==2.8.0", "numpy==2.2.6", "transformers==4.57.1", "accelerate==1.11.0"
    )
    .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
)


@app.function(
    image=img.add_local_python_source("scaled_rotation", "review_controls", "review_replay"),
    volumes={root: vol},
    gpu="H100",
    memory=49152,
    cpu=4,
    timeout=850,
    max_containers=6,
)
def run(
    src,
    dst,
    seed,
    prose,
    repos,
    steps=200,
    wide=False,
    extra=False,
    joint=False,
    panel=False,
    prefix=False,
    rotation=False,
    review=None,
    replay=False,
    neutral=None,
    locked_rotation=None,
):
    import torch as t, torch.nn.functional as F, random, itertools, time, copy, hashlib
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import snapshot_download

    start = time.time()
    rng = random.Random(67201)
    t.manual_seed(seed)
    models = []
    toks = []
    L = []
    norms = []
    cuts = []
    for tag in [src, dst]:
        repo, rev = repos[tag]
        path = snapshot_download(repo, revision=rev, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(path, padding_side="right")
        if tag == "p41":
            # The bridge processes each numeral digit as one token in both streams.
            from tokenizers.pre_tokenizers import Digits, Sequence

            tok.backend_tokenizer.pre_tokenizer = Sequence(
                [Digits(individual_digits=True), tok.backend_tokenizer.pre_tokenizer]
            )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = (
            AutoModelForCausalLM.from_pretrained(path, dtype=t.bfloat16)
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        toks.append(tok)
        models.append(m)
        net = m.base_model
        L.append(net.layers)
        cuts.append(len(net.layers) * review["pct"] // 100 if review else len(net.layers) // 2)
        norms.append(
            getattr(net, "final_layer_norm" if tag.startswith("p") else "norm")
        )

    def part(j, x, a, b, embed=False):
        net = models[j].base_model
        attr = "final_layer_norm" if [src, dst][j].startswith("p") else "norm"
        net.layers = L[j][a:b]
        setattr(net, attr, t.nn.Identity())
        try:
            if embed:
                x = net.get_input_embeddings()(x)
            if a == b:
                return x
            return net(inputs_embeds=x, use_cache=False).last_hidden_state
        finally:
            net.layers = L[j]
            setattr(net, attr, norms[j])

    def prompt(c, a, b, op, fmt=0):
        if prefix:
            start = f"{c}: List {a} and {b}.\nAnswer:\n"
            suffix = [
                f"Apply {op}.\nAnswer:\n",
                f"Use the operator {op}.\nAnswer:\n",
                f"Compute {op}.\nAnswer:\n",
                f"Solve {op}.\nAnswer:\n",
                f"Find {op}.\nAnswer:\n",
            ]
            return start + suffix[fmt]
        return [
            f"{c}: Evaluate {a} {op} {b}. Return only the integer result.\nAnswer:\n",
            f"{c}: What is {a} {op} {b}? Give the integer.\nAnswer:\n",
            f"{c}: Calculate {a} {op} {b}.\nAnswer:\n",
            f"{c}: Solve {a} {op} {b}.\nAnswer:\n",
            f"{c}: Find the result of {a} {op} {b}.\nAnswer:\n",
            f"{c}: Compute {a} {op} {b}.\nAnswer:\n",
            f"{c}: {a} {op} {b} =\n",
            f"{c}: Please tell me the value of {a} {op} {b}. Output just a number.\nAnswer:\n",
            f"{c}: Evaluate {a} {op} {b}. Return only the integer result.\nResult:\n",
            f"{c}: Find the answer.\n{a} {op} {b}\nAnswer:\n",
        ][fmt]

    colors = ["Red", "Blue"]
    syms = ["&&&", "###", "%%%", "@@@"]

    def lookup(x, j):
        return models[j].base_model.get_input_embeddings()(x)

    @t.no_grad()
    def collect(txt):
        data = [[], []]
        emb = []
        for k in range(0, len(txt), 64):
            idx = []
            hs = []
            inputs = []
            for j, tok in enumerate(toks):
                en = tok(
                    txt[k : k + 64],
                    padding=True,
                    truncation=True,
                    max_length=48,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                    return_tensors="pt",
                )
                off = en.pop("offset_mapping").tolist()
                idx.append(
                    {
                        (u, v): (u, p)
                        for u, row in enumerate(off)
                        for p, (_, v) in enumerate(row)
                        if v
                    }
                )
                x = en.input_ids.cuda()
                inputs.append(lookup(x, j))
                hs.append(part(j, inputs[-1], 0, cuts[j]))
            common = sorted(idx[0].keys() & idx[1].keys())
            for j in range(2):
                pos = tuple(map(list, zip(*(idx[j][z] for z in common))))
                data[j].append(hs[j][pos])
                if j == 0:
                    emb.append(inputs[j][pos])
        return t.cat(data[0]), t.cat(data[1]), t.cat(emb)

    @t.no_grad()
    def fit(x, y):
        x = x.float()
        y = y.float()
        w = 1 / (y.norm(dim=1, keepdim=True) + 1e-6)
        mass = w.square() / w.square().sum()
        a = (mass * x).sum(0)
        b = (mass * y).sum(0)
        x = (x - a) * w
        y = (y - b) * w
        g = x.T @ x
        g.diagonal().add_(g.diagonal().mean() * 1e-4)
        W = t.linalg.solve(g, x.T @ y)
        return W, b - a @ W

    def project(z, m):
        w, b = m
        return (z.float() @ w + b).bfloat16()

    # Partition pairs without consulting answers.
    pairs = list(itertools.combinations(range(11, 100), 2))
    pairs = [p for p in pairs if all(x % 10 for x in p)]
    rng.shuffle(pairs)
    pairs = [p if rng.randrange(2) else p[::-1] for p in pairs]
    anchors = pairs[:512]

    def questions(ops, fmt):
        return [
            prompt(c, a, b, op, fmt) + str(rng.randrange(1000, 10000))
            for i, (a, b) in enumerate(anchors)
            for c in colors
            for op in [ops[i % len(ops)]]
        ]

    maps = {}
    for name, texts in [
        ("prose", prose[:900]),
        ("generic", questions(["+", "-", "*", "/"], 0) + prose[:512]),
        ("template", questions(syms, 0)),
    ]:
        x, y, e = collect(texts)
        maps[name] = fit(x, y)
        if review and name != "template":
            from scaled_rotation import fit_rotation
            maps[name + "_rotation"] = fit_rotation(x, y)
        if name == "template":
            if rotation:
                from scaled_rotation import fit_rotation
                maps["rotation"] = fit_rotation(x, y)
            maps["static"] = fit(e, y)
            maps["shuffle"] = fit(x, y.roll(367, 0))
        del x, y, e
    if extra:
        for name, txt in [
            ("bare", [q[:-4] for q in questions(syms, 0)]),
            ("other_format", questions(syms, 4)),
            ("unseen_symbols", questions(["+", "-", "*", "/"], 0)),
            (
                "incidental",
                [
                    f"Note {syms[i % 4]} {a} and {v} on {c} paper.\nAnswer:\n{rng.randrange(1000, 10000)}"
                    for i, (a, v) in enumerate(anchors)
                    for c in colors
                ],
            ),
            ("small", questions(syms, 0)[:128]),
        ]:
            x, y, e = collect(txt)
            maps[name] = fit(x, y)
            del x, y, e
    print(src, dst, seed, "frozen", flush=True)

    # Generate decoder, rule labels only now.
    def digest(m):
        return hashlib.sha256(
            b"".join(z.cpu().contiguous().numpy().tobytes() for z in m)
        ).hexdigest()

    if locked_rotation:
        base = Path(root) / "neutral-prefix-maps"
        if locked_rotation == "publish":
            key = digest(maps["rotation"])
            base.mkdir(parents=True, exist_ok=True)
            t.save([v.cpu() for v in maps["rotation"]], base / f"{key}.pt")
            vol.commit()
            return {"digest": key}
        vol.reload()
        maps["rotation"] = [v.cuda() for v in t.load(base / f"{locked_rotation}.pt", weights_only=True)]
        assert digest(maps["rotation"]) == locked_rotation

    frozen = {k: digest(v) for k, v in maps.items()}
    rng = random.Random(seed)
    alpha = list("123456789")
    rng.shuffle(alpha)
    tables = [
        str.maketrans("123456789", "".join(alpha[i:] + alpha[:i])) for i in (0, 4)
    ]
    ops = list(range(4))
    rng.shuffle(ops)

    if review:
        ops = list(range(4))
        random.Random(3801 + (([2401,2417,2441].index(seed) + review["shift"]) % 3)).shuffle(ops)

    def decode(a, c):
        return int(str(a).translate(tables[c]))

    def solve(a, b, r):
        x = str(a)
        y = str(b)
        return [y + x, x[0] + y[0] + x[1] + y[1], str(a + b), str(abs(a - b))][r]

    used = {tuple(sorted(x)) for x in anchors}
    evalpairs = []
    codebooks = [tables]
    if review:
        codebooks = []
        for key in [2401,2417,2441]:
            perm = list("123456789")
            random.Random(key).shuffle(perm)
            codebooks.append([str.maketrans("123456789", "".join(perm[i:]+perm[:i])) for i in (0,4)])
    for a, b in pairs[512:]:
        group = {tuple(sorted((a, b)))} | {
            tuple(sorted((int(str(a).translate(table)), int(str(b).translate(table))))) for book in codebooks for table in book
        }
        if not group & used:
            used.update(group)
            evalpairs.append((a, b))
        if len(evalpairs) == 128:
            break
    assert len(evalpairs) == 128
    rest = [p for p in pairs if tuple(sorted(p)) not in used]
    train = rest[:1024]

    # Source task only: coded values in lists. Match the source's own clean midpoint.
    def ids(j, txt):
        return toks[j](
            txt, add_special_tokens=False, padding=True, return_tensors="pt"
        ).input_ids.cuda()

    def native(j, x):
        return part(j, x, 0, cuts[j], True)

    def chunks(j, x):
        return t.cat([native(j, xx) for xx in x.split(64)])

    aa = []
    bb = []
    for a, b in rest[1024:]:
        if any(tuple(sorted((decode(a, c), decode(b, c)))) in used for c in range(2)):
            continue
        for c, col in enumerate(colors):
            fmt = rng.choice(
                [
                    "List {} and {}.",
                    "Numbers {} or {}.",
                    "Given {} , {}.",
                    "Use {} then {}.",
                ]
            )
            suf = "\nAnswer:\n" + str(rng.randrange(1000, 10000))
            aa.append(col + ": " + fmt.format(a, b) + suf)
            bb.append(col + ": " + fmt.format(decode(a, c), decode(b, c)) + suf)
        if len(aa) >= 1024:
            break
    def data_prefix(text):
        return "Data:" + text.split(":", 1)[1]

    if neutral:
        assert neutral in {"answerer", "reader", "both"}
        for tok in toks:
            sequences = [tok.encode(word + ": List 31", add_special_tokens=False) for word in ("Red", "Blue", "Data")]
            assert all(len(row) == len(sequences[0]) and row[1:] == sequences[0][1:] for row in sequences)
        if neutral in {"reader", "both"}:
            bb = [data_prefix(q) for q in bb]

    xa = ids(0, aa)
    xb = ids(0, bb)
    assert xa.shape == xb.shape
    target = chunks(0, xb)
    mask = xa != xb
    assert mask.sum(1).max() <= (5 if neutral in {"reader", "both"} else 4)

    def trainable(j, start, end):
        b = L[j][start:end].float().requires_grad_(True)
        return b, t.optim.AdamW(b.parameters(), lr=1e-4, weight_decay=0.01, fused=True)

    def step(loss, b, opt):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(b.parameters(), 1)
        opt.step()

    before = copy.deepcopy(L[0][:3])
    b, opt = trainable(0, 0, 3)
    for i in range(0 if review else steps):
        ix = t.randint(len(xa), (32,), device="cuda")
        with t.autocast("cuda", dtype=t.bfloat16):
            h = native(0, xa[ix]).float()
            goal = target[ix].float()
            dist = (h - goal).square().sum(-1) / goal.square().sum(-1).clamp_min(1e-6)
            loss = (dist * (1 + mask[ix] * 4)).mean()
        step(loss, b, opt)
    b.requires_grad_(False).bfloat16()
    del opt, b
    print(src, "reader", len(aa), (0 if review else loss.item()), flush=True)

    def data(j, qs, answers):
        x = ids(j, qs)
        tok = toks[j]
        yi = [
            tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
            for a in answers
        ]
        assert all(len(y) == len(a) + 1 for a, y in zip(answers, yi))
        lens = t.tensor([len(y) for y in yi], device="cuda")
        y = t.tensor([y + [-100] * (5 - len(y)) for y in yi], device="cuda")
        al = t.tensor(
            [len(z) for z in tok(qs, add_special_tokens=False).input_ids], device="cuda"
        )
        at = al[:, None] - 1 + t.arange(5, device="cuda")
        x = F.pad(x, (0, 4), value=tok.pad_token_id)
        x.scatter_(1, at[:, 1:], y[:, :4].masked_fill(y[:, :4] < 0, tok.pad_token_id))
        return x, y, at, lens

    def logits(j, z, at):
        h = part(j, z, cuts[j], len(L[j]))
        h = norms[j](h[t.arange(len(z), device="cuda")[:, None], at])
        return models[j].get_output_embeddings()(h).float()

    if review:
        rng = random.Random(4693)
        t.manual_seed(4693)
    qs = []
    ys = []
    for i, (a, v) in enumerate(train):
        for idx, sym in enumerate(syms):
            qs.append(
                prompt(
                    colors[rng.randrange(2)],
                    a,
                    v,
                    sym,
                    rng.choice([0, 2, 3]) if wide else 0,
                )
            )
            ys.append(solve(a, v, ops[idx]))
    if neutral in {"answerer", "both"}:
        qs = [data_prefix(q) for q in qs]
        assert all(q.startswith("Data:") and "Red" not in q and "Blue" not in q for q in qs)
    x, y, at, lens = data(1, qs, ys)
    z = chunks(1, x)
    prior = copy.deepcopy(L[1][cuts[1] : cuts[1] + 2])
    b, opt = trainable(1, cuts[1], cuts[1] + 2)
    for i in range(steps):
        ix = t.randint(len(x), (48,), device="cuda")
        with t.autocast("cuda", dtype=t.bfloat16):
            pred = logits(1, z[ix], at[ix])
            loss = F.cross_entropy(pred.flatten(0, 1), y[ix].flatten())
        step(loss, b, opt)
    b.requires_grad_(False).bfloat16()
    print(dst, "answerer", loss.item(), flush=True)
    del opt, b, z, pred
    out = dict(
        src=src,
        dst=dst,
        seed=seed,
        digests=frozen,
        wide=wide,
        steps=steps,
        ops=ops,
        alphabet=alpha,
        test=evalpairs,
        train=train,
        anchors=anchors,
        reader_examples=len(aa),
        scores={},
    )

    if review:
        from review_controls import controls
        return controls(locals())

    @t.no_grad()
    def evaluate(fmt):
        enc = []
        clean = []
        ans = []
        swapped = []
        for rule in range(4):
            sym = syms[ops.index(rule)]
            for a, v in evalpairs:
                for c, col in enumerate(colors):
                    u, w = decode(a, c), decode(v, c)
                    enc.append(prompt(col, a, v, sym, fmt))
                    clean.append(prompt(col, u, w, sym, fmt))
                    swapped.append(prompt(colors[1 - c], a, v, sym, fmt))
                    ans.append(solve(u, w, rule))
        results = {}

        def read(name, j, zz, pack):
            x, y, at, lens = pack
            pred = t.cat(
                [
                    logits(j, zz[i : i + 48], at[i : i + 48]).argmax(-1)
                    for i in range(0, len(x), 48)
                ]
            )
            _, y, _, goldlens = data(j, enc, ans)
            assert t.equal(lens, goldlens)
            ok = pred == y
            results[name] = [
                (ok | (t.arange(5, device="cuda") >= lens[:, None] - 1))
                .all(-1)
                .tolist(),
                (ok | (y < 0)).all(-1).tolist(),
            ]

        for name, q in [("native", clean), ("no_decode", enc)]:
            if neutral in {"answerer", "both"}:
                q = [data_prefix(text) for text in q]
            pack = data(1, q, ans)
            read(name, 1, chunks(1, pack[0]), pack)
        pack = data(0, enc, ans)
        z = chunks(0, pack[0])
        read("reader_alone", 0, z, pack)
        for name, m in maps.items():
            if fmt >= 2 and name != "template":
                continue
            v = lookup(pack[0], 0) if name == "static" else z
            read(name, 1, project(v, m), pack)

        # Independent greedy check. No answer tokens in input before generation.
        def free_check():
            alive = list(range(len(enc)))
            exact = [False] * len(enc)
            dig = [False] * len(enc)
            for n in range(5):
                if not alive:
                    break
                txt = [
                    enc[i] + ans[i][:n] for i in alive
                ]  # surviving prefixes equal prior generated tokens
                q = toks[0](
                    txt, add_special_tokens=False, padding=True, return_tensors="pt"
                )
                x = q.input_ids.cuda()
                at = q.attention_mask.sum(1, keepdim=True).cuda() - 1
                v = project(chunks(0, x), maps["template"])
                pp = t.cat(
                    [
                        logits(1, v[j : j + 48], at[j : j + 48])[:, 0].argmax(-1)
                        for j in range(0, len(x), 48)
                    ]
                ).tolist()
                nxt = []
                for i, p in zip(alive, pp):
                    if n == len(ans[i]):
                        dig[i] = True
                        exact[i] = p == toks[1].eos_token_id
                    elif toks[1].decode([p]) == ans[i][n]:
                        nxt.append(i)
                alive = nxt
            results["greedy"] = [dig, exact]

        free_check()
        if fmt >= 2:
            return results
        fitted = L[1][cuts[1] : cuts[1] + 2]
        for i in range(2):
            L[1][cuts[1] + i] = prior[i]
        read("base_answerer", 1, project(z, maps["template"]), pack)
        for i in range(2):
            L[1][cuts[1] + i] = fitted[i]
        wrong = data(0, swapped, ans)
        read("wrong_code", 1, project(chunks(0, wrong[0]), maps["template"]), wrong)
        trained = L[0][:3]
        for i in range(3):
            L[0][i] = before[i]
        read("untrained", 1, project(chunks(0, pack[0]), maps["template"]), pack)
        raw = chunks(0, pack[0])
        digit_tokens = t.tensor(
            [toks[0].encode(str(d), add_special_tokens=False)[0] for d in range(10)],
            device="cuda",
        )
        pos = t.arange(pack[0].shape[1], device="cuda")[None, :]
        operands = t.isin(pack[0], digit_tokens) & (pos <= pack[2][:, :1])
        assert (operands.sum(1) == 4).all()
        for name, mask in [
            ("operand_only", operands),
            ("except_operand", ~operands),
            ("last", pos == pack[2][:, :1]),
        ]:
            read(
                name,
                1,
                project(t.where(mask[:, :, None], z, raw), maps["template"]),
                pack,
            )
        oracle = data(0, clean, ans)
        read("clean_bridge", 1, project(chunks(0, oracle[0]), maps["template"]), oracle)
        for i in range(3):
            L[0][i] = trained[i]
        print(
            src,
            dst,
            fmt,
            {
                k: [sum(v[0][i : i + 256]) for i in range(0, 1024, 256)]
                for k, v in results.items()
            },
            flush=True,
        )
        return results

    for fmt in range(10) if panel else [0, 1]:
        out["scores"][str(fmt)] = evaluate(fmt)
    if extra:
        # Read the code back as a four-digit string on held-out lists.
        import re

        prompts = [q[:-4] for q in aa]
        answers = ["".join(re.findall("[0-9]", q[:-4])) for q in bb]
        assert all(len(x) == 4 for x in answers)
        x0, y0, at0, _ = data(0, prompts, answers)
        held = [
            (
                f"{col}: List {a} and {v}.\nAnswer:\n",
                str(decode(a, c)) + str(decode(v, c)),
            )
            for a, v in evalpairs
            for c, col in enumerate(colors)
        ]
        hx, hy, hat, _ = data(0, *zip(*held))

        @t.no_grad()
        def check():
            pred = t.cat(
                [
                    logits(0, native(0, x), at).argmax(-1)
                    for x, at in zip(hx.split(32), hat.split(32))
                ]
            )
            if prefix:
                out["list_strict_" + tag] = (pred == hy).all(1).tolist()
            return (pred[:, :4] == hy[:, :4]).all(1).tolist()

        tag = "hidden"
        out["list_hidden"] = check()
        if joint:
            # Identical teacher-forced sequences and minibatches. Target from the unmodified reader alone.
            for i in range(3):
                L[0][i] = before[i]
            xclean, _, _, _ = data(0, [q[:-4] for q in bb], answers)
            matched = chunks(0, xclean).float()
            assert xclean.shape == x0.shape
            saved_rng = t.cuda.get_rng_state()
        for scale in [0, 10] if prefix else [0, 10, 100, None] if joint else [0]:
            if joint:
                t.cuda.set_rng_state(saved_rng)
            for i in range(3):
                L[0][i] = copy.deepcopy(before[i])
            b, opt = trainable(0, 0, 3)
            for i in range(steps):
                ix = t.randint(len(x0), (32,), device="cuda")
                with t.autocast("cuda", dtype=t.bfloat16):
                    h = native(0, x0[ix])
                    yhat = logits(0, h, at0[ix])
                    loss = F.cross_entropy(yhat.flatten(0, 1), y0[ix].flatten())
                    if joint:
                        mse = (h.float() - matched[ix]).square().sum(-1) / matched[
                            ix
                        ].square().sum(-1).clamp_min(1e-6)
                        mse = (mse * (1 + (x0[ix] != xclean[ix]) * 4)).mean()
                        loss = mse if scale is None else loss + scale * mse
                step(loss, b, opt)
            b.requires_grad_(False).bfloat16()
            del opt, b, yhat
            tag = str(scale) if joint else "ce"
            out["list_" + tag] = check()
            print(src, dst, seed, tag, sum(out["list_" + tag]), flush=True)
            if replay:
                from review_replay import replay_reader
                out.setdefault("replay", {})[tag] = replay_reader(locals())
            for fmt in [0, 1]:
                qq = [
                    prompt(col, a, v, syms[ops.index(r)], fmt)
                    for r in range(4)
                    for a, v in evalpairs
                    for col in colors
                ]
                answers = [
                    solve(decode(a, c), decode(v, c), r)
                    for r in range(4)
                    for a, v in evalpairs
                    for c, col in enumerate(colors)
                ]
                xev, _, atev, _ = data(0, qq, answers)
                if prefix and fmt == 0:
                    assert all(
                        row[:n].equal(hh[:n])
                        for row, hh, n in zip(xev[:256], hx, (hat[:, 0] + 1).tolist())
                    )
                _, yy, _, ll = data(1, qq, answers)
                states = chunks(0, xev)
                for bridge in (["template", "rotation"] if rotation else ["template"]):
                    suffix = "_rotation" if bridge == "rotation" else ""
                    xx = project(states, maps[bridge])
                    pp = t.cat(
                        [
                            logits(1, z, at).argmax(-1)
                            for z, at in zip(xx.split(48), atev.split(48))
                        ]
                    )
                    ok = pp == yy
                    out["scores"][str(fmt)][tag + "_reader" + suffix] = [
                        (ok | (t.arange(5, device="cuda") >= ll[:, None] - 1))
                        .all(1)
                        .tolist(),
                        (ok | (yy < 0)).all(1).tolist(),
                    ]
    assert frozen == {k: digest(v) for k, v in maps.items()}
    out["time"] = time.time() - start
    return out


@app.local_entrypoint()
def main(
    extra: bool = False,
    joint: bool = False,
    panel: bool = False,
    more: bool = False,
    prefix: bool = False,
    rotation: bool = False,
):
    if prefix:
        joint = True
    if joint:
        extra = True
    repos = json.load(open("../inputs/models.json"))
    prose = [s for s, _ in json.load(open("../inputs/passages.json"))]
    folder = "joint" if joint else "controls" if extra else "confirm"
    if panel:
        folder = "panel"
    if more:
        folder = "more"
    if prefix:
        folder = "prefix"
    if rotation:
        assert prefix
        folder = "operator_results"
    Path(folder).mkdir(exist_ok=True)
    jobs = [
        (s, d, k, prose, repos, 200, False, extra, joint, panel, prefix, rotation, None, False, None,
         "0c8998646cd953834e7f190af2edeb6e10b8887fa62f69425e612eb006af7ffc" if rotation and s == "sm" and d == "q15" else None)
        for k in ([2281, 2293, 2309] if prefix else [67207, 67231, 67339])
        for s, d in (
            [("p41", "q3b"), ("sm", "q30"), ("sm", "q05")]
            if more
            else [("sm", "q3b"), ("sm", "q15")]
            if panel
            else [("sm", "q3b"), ("sm", "q15"), ("q3b", "sm"), ("q15", "sm")]
        )
        if (not joint or d == "q3b" or prefix)
        and (not extra or s == "sm")
        and not Path(f"{folder}/{s}_{d}_{k}.json").exists()
    ]
    for r in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERROR", repr(r))
            continue
        key = f"{r['src']}_{r['dst']}_{r['seed']}_{int(r['wide'])}"
        Path(f"{folder}/{r['src']}_{r['dst']}_{r['seed']}.json").write_text(
            json.dumps(r)
        )
        print("saved", key, r["time"], flush=True)

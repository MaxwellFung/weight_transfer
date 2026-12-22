"""One locked prose-only interface for four independently taught computations."""

from pathlib import Path
import json
import modal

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
app = modal.App("graft-common-interface")


@app.function(
    image=img.add_local_python_source("scaled_rotation", "causal_order", "dual_reader"),
    volumes={root: vol},
    gpu="H100",
    timeout=1450,
    max_containers=4,
)
def trial(
    dst,
    seed,
    repos,
    prose,
    expanded=False,
    transfer=False,
    reverse=False,
    audit=False,
    natural=False,
    locked=None,
    followup=None,
):
    import torch as t
    import torch.nn.functional as F
    import random, copy, hashlib, itertools
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download
    from scaled_rotation import fit_rotation

    toks = []
    models = []
    enc = []
    tail = []
    src = "q15" if reverse else "sm"
    for key in (src, dst):
        path = snapshot_download(
            repos[key][0], revision=repos[key][1], local_files_only=True
        )
        tok = AutoTokenizer.from_pretrained(path)
        tok.pad_token = tok.eos_token
        model = (
            AutoModelForCausalLM.from_pretrained(path, dtype=t.bfloat16)
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        net = model.base_model
        cut = len(net.layers) // 2
        lo = copy.copy(net)
        lo._modules = net._modules.copy()
        lo.layers = net.layers[:cut]
        lo.norm = t.nn.Identity()
        hi = copy.copy(net)
        hi._modules = net._modules.copy()
        hi.layers = net.layers[cut:]
        toks.append(tok)
        models.append(model)
        enc.append(lo)
        tail.append(hi)

    def lower(j, x):
        return enc[j](input_ids=x, use_cache=False).last_hidden_state

    def upper(j, h, at):
        v = tail[j](inputs_embeds=h, use_cache=False).last_hidden_state
        return (
            models[j].lm_head(v[t.arange(len(v), device="cuda")[:, None], at]).float()
        )

    families = ["number", "alias", "word", "record"]
    aliases = "elm oak pine ash reed moss fern birch".split()
    if reverse:
        aliases[4], aliases[7] = "iron", "silk"
    people = "Alice David Mary Peter James Susan Robert Sarah".split()
    words = "hot cold large small fast slow light dark".split()
    invented = "lake rock sand dust grass cloud stone rain".split()
    colors = "red blue pink gold gray black green brown".split()
    animals = "cat dog pig hen cow fox owl rat".split()

    def question(f, i, c, a, b, op, alt=False):
        if natural:
            statement = {
                "number": f"the two numbers were {a} and {b}",
                "alias": f"the person was {a}",
                "word": f"the word was {a}",
                "record": f"the left field was {a} and the right field was {b}",
            }
            pre = (
                f"In entry {i} of the {c} book, "
                + statement[f]
                + ". The decoded entry reads"
            )
            return (
                pre
                if op is None
                else pre + f" as follows. Under the {op} rule, the answer is"
            )
        objects = {
            "number": f"Numbers: {a} and {b}.",
            "alias": f"Person: {a}.",
            "word": f"Word: {a}.",
            "record": f"Left: {a}. Right: {b}.",
        }
        # Case identifiers define nuisance contexts. They never index any target.
        q = f"Case {i}. {c}. " + objects[f] + "\nValue:"
        return (
            q
            if op is None
            else q
            + (f"\nUse rule {op}.\nAnswer:" if alt else f"\nApply {op}.\nAnswer:")
        )

    def task_words(f):
        return (
            aliases + people
            if f == "alias"
            else invented + words
            if f == "word"
            else list("12345678")
        )

    cr = random.Random(56789)
    anchors = []
    for f in families:
        vocab = task_words(f)
        for k in range(256):
            anchors.append(
                question(
                    f,
                    cr.randrange(100, 300),
                    cr.choice(["Red", "Blue"]),
                    cr.choice(vocab),
                    cr.choice(vocab),
                    cr.choice(["north", "south"]),
                )
                + " "
                + cr.choice(colors + animals + list("12345678"))
            )

    def states(texts):
        vals = [[], []]
        with t.no_grad():
            for i in range(0, len(texts), 32):
                h = []
                positions = []
                for j in range(2):
                    z = toks[j](
                        texts[i : i + 32],
                        padding=True,
                        truncation=True,
                        max_length=48,
                        add_special_tokens=False,
                        return_offsets_mapping=True,
                        return_tensors="pt",
                    )
                    h.append(lower(j, z.input_ids.cuda()))
                    positions.append(
                        {
                            (r, end): (r, p)
                            for r, row in enumerate(z.offset_mapping.tolist())
                            for p, (_, end) in enumerate(row)
                            if end
                        }
                    )
                idx = sorted(positions[0].keys() & positions[1].keys())
                for j in range(2):
                    r, p = zip(*(positions[j][k] for k in idx))
                    vals[j].append(h[j][list(r), list(p)])
        return [t.cat(v) for v in vals]

    path = Path(root) / "handoff-frozen-prose-v1" / f"{dst}.pt"
    if locked == "load":
        vol.reload()
        payload = t.load(path, weights_only=True)
        maps = payload["maps"]
        n = payload["positions"]
    else:
        corpora = [states(prose[:1200]), states(anchors)]
        n = min(len(v[0]) for v in corpora)
        maps = {}
        for name, (x, y) in zip(("prose", "format"), corpora):
            g = t.Generator(device="cuda").manual_seed(8841)
            ix = t.randperm(len(x), generator=g, device="cuda")[:n]
            maps[name] = fit_rotation(x[ix], y[ix])
            if name == "prose":
                maps["mismatch"] = fit_rotation(x[ix], y[ix].roll(429, 0))
        if expanded:
            extra = states(prose[1200:])
            full = [t.cat((a, b)) for a, b in zip(corpora[0], extra)]
            maps["all_prose"] = fit_rotation(*full)
            expanded_n = len(full[0])
            del extra, full
        if transfer:
            alternatives = {}
            # Shared punctuation and field positions without any family-specific field name.
            v = "boat house street dog bird table lamp chair".split()
            public = random.Random(16812)
            alternatives["scaffold"] = [
                f"Case {public.randrange(100, 300)}. {public.choice(['Red', 'Blue'])}. Item: {public.choice(v)} and {public.choice(v)}.\nValue:\nApply {public.choice(['north', 'south'])}.\nAnswer: {public.choice(v)}"
                for _ in range(1024)
            ]
            # A generic reading instruction with the natural next text; no benchmark frame or assigned meanings.
            alternatives["reading"] = [
                "Read this passage: "
                + " ".join(txt.split()[:9])
                + "\nWhat comes next?\nAnswer: "
                + " ".join(txt.split()[9:16])
                for txt in prose[:2400]
                if len(txt.split()) >= 12
            ]
            for i, f in enumerate(families):
                alternatives[f] = anchors[: 256 * i] + anchors[256 * (i + 1) :]
            arrays = {k: states(text) for k, text in alternatives.items()}
            compare_n = min(len(x) for x, y in list(arrays.values()) + corpora)
            for k, (x, y) in dict(arrays, prose=corpora[0], format=corpora[1]).items():
                g = t.Generator(device="cuda").manual_seed(8841)
                ix = t.randperm(len(x), generator=g, device="cuda")[:compare_n]
                maps["transfer_" + k] = fit_rotation(x[ix], y[ix])
            del arrays
        del corpora, x, y

    def digest():
        return {
            k: hashlib.sha256(
                b"".join(z.detach().cpu().numpy().tobytes() for z in v)
            ).hexdigest()
            for k, v in maps.items()
        }

    hashes = digest()
    if locked == "save":
        path.parent.mkdir(exist_ok=True)
        t.save({"maps": maps, "positions": n}, path)
        vol.commit()
        return dict(dst=dst, hashes=hashes, positions=n)
    orig_r = copy.deepcopy(enc[0].layers[:3])
    orig_a = copy.deepcopy(tail[1].layers[:2])

    def restore():
        for i, b in enumerate(orig_r):
            enc[0].layers[i] = copy.deepcopy(b)
        for i, b in enumerate(orig_a):
            tail[1].layers[i] = copy.deepcopy(b)

    def pack(j, qs, ys):
        tok = toks[j]
        rows = tok(qs, add_special_tokens=False).input_ids
        answers = tok([" " + s for s in ys], add_special_tokens=False).input_ids
        amax = max(len(y) + 1 for y in answers)
        yy = [y + [tok.eos_token_id] + [-100] * (amax - len(y) - 1) for y in answers]
        x = [r + y for r, y in zip(rows, answers)]
        width = max(map(len, x))
        x = t.tensor(
            [r + [tok.pad_token_id] * (width - len(r)) for r in x], device="cuda"
        )
        at = t.tensor([len(r) - 1 for r in rows], device="cuda")[:, None] + t.arange(
            amax, device="cuda"
        )
        at.clamp_max_(width - 1)
        return x, t.tensor(yy, device="cuda"), at

    def optimizer(part):
        return t.optim.AdamW(
            part.float().requires_grad_(True).parameters(), lr=1e-4, fused=True
        )

    def step(loss, part, opt):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(part.parameters(), 1)
        opt.step()

    def cached(j, x):
        with t.no_grad():
            return t.cat([lower(j, p) for p in x.split(48)])

    last_generation = {}

    @t.no_grad()
    def generate(qs, j, method=None):
        # Continue arbitrary erroneous outputs too. Scores require the exact string and stop.
        tok = toks[1 if method else j]
        strings = [""] * len(qs)
        stopped = [False] * len(qs)
        for _ in range(6):
            active = [i for i, z in enumerate(stopped) if not z]
            if not active:
                break
            for i in range(0, len(active), 48):
                ix = active[i : i + 48]
                z = toks[j](
                    [qs[k] + strings[k] for k in ix],
                    add_special_tokens=False,
                    padding=True,
                    return_tensors="pt",
                )
                h = lower(j, z.input_ids.cuda())
                at = z.attention_mask.sum(1, keepdim=True).cuda() - 1
                if method:
                    w, b = maps[method]
                    h = (h.float() @ w + b).bfloat16()
                pred = upper(1 if method else j, h, at)[:, 0].argmax(-1).tolist()
                for k, p in zip(ix, pred):
                    if p == tok.eos_token_id:
                        stopped[k] = True
                    else:
                        strings[k] += tok.decode(
                            [p], clean_up_tokenization_spaces=False
                        )
        last_generation.update(strings=strings, stopped=stopped)
        return [s if z else None for s, z in zip(strings, stopped)]

    if followup == "dual":
        from dual_reader import dual_trial
        return dual_trial(locals())
    if followup == "order":
        from causal_order import order_trial
        return order_trial(locals())
    results = {}
    for fi, f in enumerate(families):
        restore()
        rng = random.Random(seed + fi)
        perm = [rng.sample(range(8), 8) for _ in range(2)]
        facts = [rng.sample(colors, 8), rng.sample(animals, 8)]
        rules = rng.sample([0, 1], 2)
        layouts = rng.sample([0, 1], 2)
        allpairs = list(itertools.permutations(range(8), 2))
        rng.shuffle(allpairs)
        # Both the answerer's inputs and the coded reader's inputs exclude native test pairs.
        held = allpairs[:6]
        blocked = set(held)

        def dec(i, j, c):
            if f == "record":
                return (j, i) if layouts[c] else (i, j)
            return perm[c][i], perm[c][j]

        for i, j in held:
            for c in range(2):
                blocked.add(dec(i, j, c))
        pool = [
            (i, j)
            for i, j in allpairs
            if (i, j) not in blocked
            and all(dec(i, j, c) not in blocked for c in range(2))
        ]
        assert len(pool) >= 5

        def render(case, c, i, j, o, plain, alt=False):
            vocabulary = (
                (people if plain else aliases)
                if f == "alias"
                else (words if plain else invented)
                if f == "word"
                else list("12345678")
            )
            return question(
                f,
                case,
                ["Red", "Blue"][c],
                vocabulary[i],
                vocabulary[j],
                None if o is None else ["north", "south"][o],
                alt,
            )

        def value(i, j):
            if f == "alias":
                return people[i]
            if f == "word":
                return words[i]
            return str(i + 1) + str(j + 1)

        def answer(i, j, o):
            r = rules[o]
            if f == "number":
                return str(abs(i - j) if r else i + j + 2)
            if f == "alias":
                return facts[r][i]
            if f == "word":
                return words[i ^ 1] if r else words[i]
            return str(j + 1) + str(i + 1) if r else str(i + 1) + str(j + 1)

        rt = []
        pt = []
        ry = []
        aq = []
        ay = []
        for _ in range(1024):
            i, j = rng.choice(pool)
            c = rng.randrange(2)
            case = rng.randrange(300, 700)
            if f in ("alias", "word"):
                i, j = rng.randrange(8), rng.randrange(8)
            u, v = dec(i, j, c)
            rt.append(render(case, c, i, j, None, False))
            pt.append(render(case, c, u, v, None, True))
            ry.append(value(u, v))
            i, j = rng.choice([p for p in allpairs if p not in blocked])
            if f in ("alias", "word"):
                i, j = rng.randrange(8), rng.randrange(8)
            c = rng.randrange(2)
            o = rng.randrange(2)
            aq.append(render(rng.randrange(700, 900), c, i, j, o, True))
            ay.append(answer(i, j, o))
        rx, rtarget, ra = pack(0, rt, ry)
        cx, _, ca = pack(0, pt, ry)
        assert rx.shape == cx.shape and t.equal(ra, ca), (f, "unequal token boundaries")
        ax, ay, aa = pack(1, aq, ay)
        teacher = cached(0, cx)
        clean = cached(1, ax)
        test = []
        inputs = []
        correct = []
        expected = []
        for i, j in (
            held if f in ("number", "record") else [(i, (i + 1) % 8) for i in range(8)]
        ):
            for c, o in itertools.product(range(2), range(2)):
                for rep in range(4):
                    case = rng.randrange(1000, 9999)
                    u, v = dec(i, j, c)
                    test.append((case, c, i, j, o))
                    inputs.append(render(case, c, i, j, o, False))
                    correct.append(render(case, c, u, v, o, True))
                    expected.append(" " + answer(u, v, o))
        rows = {}

        def score(pred, gold):
            return [p == s for p, s in zip(pred, gold)]

        part = tail[1].layers[:2]
        opt = optimizer(part)
        t.manual_seed(seed)
        for _ in range(180):
            ix = t.randint(len(ax), (48,), device="cuda")
            with t.autocast("cuda", dtype=t.bfloat16):
                loss = F.cross_entropy(
                    upper(1, clean[ix], aa[ix]).flatten(0, 1), ay[ix].flatten()
                )
            step(loss, part, opt)
        part.bfloat16().requires_grad_(False)
        del opt, clean
        rows["native"] = score(generate(correct, 1), expected)
        selected = (
            list(maps)
            if not transfer
            else [
                "transfer_" + key
                for key in ("prose", "reading", "scaffold", f, "format")
            ]
        )
        for m in selected:
            rows["clean_" + m] = score(generate(correct, 0, m), expected)
            rows["base_" + m] = score(generate(inputs, 0, m), expected)
        if followup == "forecast":
            # Gold outputs and scores on the reserved second half play no role in this forecast.
            items = list(dict.fromkeys((i,j) for _,c,i,j,o in test))
            eligible = set(items[::2])
            cal = [(i,j) in eligible for _,c,i,j,o in test]
            predictions = {k:sum(v for v,keep in zip(arr,cal) if keep)/sum(cal)
                           for k,arr in rows.items()}
        for objective in ("output", "matched"):

            for k, bl in enumerate(orig_r):
                enc[0].layers[k] = copy.deepcopy(bl)
            part = enc[0].layers[:3]
            opt = optimizer(part)
            t.manual_seed(seed)
            for _ in range(200):
                ix = t.randint(len(rx), (32,), device="cuda")
                with t.autocast("cuda", dtype=t.bfloat16):
                    h = lower(0, rx[ix])
                    loss = F.cross_entropy(
                        upper(0, h, ra[ix]).flatten(0, 1), rtarget[ix].flatten()
                    )
                    if objective == "matched":
                        target = teacher[ix].float()
                        loss = (
                            loss
                            + 10
                            * (
                                (h.float() - target).square().sum(-1)
                                / target.square().sum(-1).clamp_min(1e-6)
                                * (1 + 4 * (rx[ix] != cx[ix]).float())
                            ).mean()
                        )
                step(loss, part, opt)
            part.bfloat16().requires_grad_(False)
            del opt
            read = generate(
                [render(case, c, i, j, None, False) for case, c, i, j, o in test], 0
            )
            rows[objective + "_reader"] = score(
                read, [" " + value(*dec(i, j, c)) for _, c, i, j, _ in test]
            )
            text = []
            valid = []
            for line, (case, c, i, j, o) in zip(read, test):
                s = (line or "").strip()
                if f in ("alias", "word"):
                    vocab = people if f == "alias" else words
                    ok = s in vocab
                    u = vocab.index(s) if ok else 0
                    v = 0
                else:
                    ok = len(s) == 2 and all(z in "12345678" for z in s)
                    u, v = [int(z) - 1 for z in s] if ok else (0, 0)
                valid.append(ok)
                text.append(render(case, c, u, v, o, True))
            rows[objective + "_text"] = [
                v and a for v, a in zip(valid, score(generate(text, 1), expected))
            ]
            for m in selected:
                rows[objective + "_" + m] = score(generate(inputs, 0, m), expected)
            if reverse:
                altinput = [
                    render(case, c, i, j, o, False, True) for case, c, i, j, o in test
                ]
                altclean = [
                    render(case, c, *dec(i, j, c), o, True, True)
                    for case, c, i, j, o in test
                ]
                rows["rewritten_native"] = score(generate(altclean, 1), expected)
                for m in ("prose", "format"):
                    rows[objective + "_rewritten_" + m] = score(
                        generate(altinput, 0, m), expected
                    )
        if audit:
            # Score answer prefixes separately to locate false negatives from stopping/format.
            for route in ("prose", "format", "mismatch"):
                pred = generate(inputs, 0, route)
                strings = last_generation["strings"]
                rows["audit_exact_" + route] = score(pred, expected)
                rows["audit_prefix_" + route] = [
                    v.startswith(y) for v, y in zip(strings, expected)
                ]
                rows["audit_stripped_prefix_" + route] = [
                    v.lstrip().startswith(y.strip()) for v, y in zip(strings, expected)
                ]
                # Closed-choice score uses ONLY the next-token logits and is an optimistic diagnostic.
                # If several possible answers share the same first token, they are indistinguishable.
                distinct = sorted(set(expected))
                tokens = [
                    toks[1].encode(y, add_special_tokens=False)[0] for y in distinct
                ]
                cand = sorted(set(tokens))
                if len(cand) > 1:
                    pred = []
                    with t.no_grad():
                        for off in range(0, len(inputs), 32):
                            z = toks[0](
                                inputs[off : off + 32],
                                padding=True,
                                add_special_tokens=False,
                                return_tensors="pt",
                            )
                            h = lower(0, z.input_ids.cuda())
                            w, b = maps[route]
                            logits = upper(
                                1,
                                (h.float() @ w + b).bfloat16(),
                                z.attention_mask.sum(1, keepdim=True).cuda() - 1,
                            )[:, 0]
                            pred.extend(
                                [cand[i] for i in logits[:, cand].argmax(1).tolist()]
                            )
                    rows["audit_choice_first_" + route] = [
                        p == tokens[distinct.index(y)] for p, y in zip(pred, expected)
                    ]
        results[f] = dict(
            test=test, scores=rows, rules=rules, perm=perm, facts=facts, layouts=layouts
        )
        if followup == "forecast":
            results[f].update(calibration=cal, forecasts=predictions)
        print(dst, seed, f, {k: sum(v) for k, v in rows.items()}, flush=True)
    assert hashes == digest()
    return dict(
        src=src,
        dst=dst,
        seed=seed,
        positions=n,
        transfer_positions=compare_n if transfer else None,
        expanded_positions=expanded_n if expanded else None,
        hashes=hashes,
        results=results,
    )


@app.local_entrypoint()
def main(
    expanded: bool = False,
    transfer: bool = False,
    reverse: bool = False,
    audit: bool = False,
    natural: bool = False,
):
    repos = json.loads(Path("../relations/sweep/models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../blind/passages.json").read_text())]
    folder = Path(
        "review_runs/natural"
        if natural
        else "review_runs/audit"
        if audit
        else "review_runs/reverse"
        if reverse
        else "review_runs/transfer"
        if transfer
        else "review_runs/expanded"
        if expanded
        else "review_runs/universal"
    )
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [
        (dst, seed, repos, prose, expanded, transfer, reverse, audit, natural)
        for dst in (("sm",) if reverse else ("q15", "q3b"))
        for seed in ((5309,) if expanded else (5309, 5417, 5563))
        if not (folder / f"{dst}_{seed}.json").exists()
    ]
    for r in trial.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("FAILED", repr(r), flush=True)
            continue
        (folder / f"{r['dst']}_{r['seed']}.json").write_text(json.dumps(r))


@app.local_entrypoint()
def locked():
    repos = json.loads(Path("../relations/sweep/models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../blind/passages.json").read_text())]
    folder = Path("review_runs/locked")
    folder.mkdir(exist_ok=True, parents=True)
    common = (False, False, False, False, False)
    for phase in ("save", "load"):
        jobs = [
            (d, k, repos, prose, *common, phase)
            for d in ("q15", "q3b")
            for k in ((0,) if phase == "save" else (5309, 5417, 5563))
            if not (folder / f"{d}_{k}.json").exists()
        ]
        for r in trial.starmap(jobs, order_outputs=False):
            (folder / f"{r['dst']}_{r.get('seed', 0)}.json").write_text(json.dumps(r))

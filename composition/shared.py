import modal, json
from pathlib import Path

app = modal.App("fixed-shared-map")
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
    image=img.add_local_python_source("scaled_rotation"),
    volumes={root: vol},
    gpu="H100",
    memory=49152,
    cpu=4,
    timeout=850,
    max_containers=6,
)
def run(src, dst, seed, prose, repos, stories, steps=200, rotation=False):
    import torch as t, torch.nn.functional as F, random, itertools, time, copy, hashlib
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import snapshot_download

    start = time.time()
    rng = random.Random(seed)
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
        cuts.append(len(net.layers) // 2)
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
        return [
            f"{c}: Evaluate {a} {op} {b}. Return only the integer result.\nAnswer:\n",
            f"{c}: What is {a} {op} {b}? Give the integer.\nAnswer:\n",
            f"{c}: Calculate {a} {op} {b}.\nAnswer:\n",
            f"{c}: Solve {a} {op} {b}.\nAnswer:\n",
            f"{c}: Find the result of {a} {op} {b}.\nAnswer:\n",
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

    import re

    def vocab(tok, pat):
        return {z[1:] for z in tok.get_vocab() if re.fullmatch(pat, z)}

    words = sorted(set.intersection(*(vocab(tok, "Ġ[a-z]{4,10}") for tok in toks)))
    names = sorted(set.intersection(*(vocab(tok, "Ġ[A-Z][a-z]{3,10}") for tok in toks)))
    rng.shuffle(names)
    rng.shuffle(words)
    forms = [
        "Agent {} has the favorite color",
        "Agent {} has the favorite animal",
        "Agent {} works as a",
        "Agent {} lives in",
    ]
    alt = [
        "The color preferred by agent {} is",
        "The animal preferred by agent {} is",
        "The occupation of agent {} is",
        "The home city of agent {} is",
    ]
    ids_f = names[:250]
    story_ids = words[:24]
    anc = words[24:4024]
    blocked = set(s.lower() for s in ids_f + story_ids)
    texts = [s for s in prose if blocked.isdisjoint(re.findall("[a-z]+", s.lower()))][
        :1000
    ]
    merged = (
        texts
        + [forms[i % 4].format(w) for i, w in enumerate(anc)]
        + [f"The story for {w} is:" for w in anc[:1500]]
        + questions(syms, 0)
    )
    maps = {}
    for name, txt in [("prose", texts), ("pooled", merged)]:
        x, y, e = collect(txt)
        if rotation:
            from scaled_rotation import fit_rotation
            maps[name] = fit_rotation(x, y)
            if name == "prose":
                budget=len(x)
            else:
                # Same number of aligned positions as the prose-only map.
                g=t.Generator(device=x.device).manual_seed(60457)
                ix=t.randperm(len(x),device=x.device,generator=g)[:budget]
                maps["pooled_matched"]=fit_rotation(x[ix],y[ix])
        else:
            maps[name] = fit(x, y)
        if name == "pooled":
            maps["static"] = fit(e, y)
            maps["misaligned"] = fit(x, y.roll(997, 0))
        del x, y, e
    full = L[0]
    random_prefix = copy.deepcopy(full[: cuts[0]])
    for mod in random_prefix.modules():
        if isinstance(mod, t.nn.Linear):
            mod.weight.normal_(std=0.02)
            if mod.bias is not None:
                mod.bias.zero_()
    L[0] = random_prefix
    x, y, e = collect(merged)
    maps["random"] = fit(x, y)
    L[0] = full
    del x, y, e

    def digest(pair):
        return hashlib.sha256(
            b"".join(z.cpu().contiguous().numpy().tobytes() for z in pair)
        ).hexdigest()

    out = dict(
        src=src,
        dst=dst,
        seed=seed,
        digests={k: digest(v) for k, v in maps.items()},
        scores={},
        nprose=len(texts),
    )
    print(src, dst, "maps locked", len(texts), flush=True)
    ops = list(range(4))
    rng.shuffle(ops)

    def solve(a, b, r):
        x = str(a)
        y = str(b)
        return [y + x, x[0] + y[0] + x[1] + y[1], str(a + b), str(abs(a - b))][r]

    def ids(j, txt):
        return toks[j](
            txt, add_special_tokens=False, padding=True, return_tensors="pt"
        ).input_ids.cuda()

    def native(j, x):
        return part(j, x, 0, cuts[j], True)

    def chunks(j, x):
        return t.cat([native(j, xx) for xx in x.split(64)])

    def trainable(j, start, end):
        b = L[j][start:end].float().requires_grad_(True)
        return b, t.optim.AdamW(b.parameters(), lr=1e-4, weight_decay=0.01, fused=True)

    def step(loss, b, opt):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(b.parameters(), 1)
        opt.step()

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

    def mapped(name, x):
        if name == "native":
            return chunks(1, x)
        if name == "random":
            L[0] = random_prefix
        z = lookup(x, 0) if name == "static" else chunks(0, x)
        L[0] = full
        return project(z, maps[name])

    modes = ["native","prose","pooled","pooled_matched"] if rotation else ["native", *maps]
    # All experiments use different recipient copies from the same pretrained model.
    pristine = copy.deepcopy(L[1][cuts[1] :])

    def reset():
        for i, v in enumerate(copy.deepcopy(pristine)):
            L[1][cuts[1] + i] = v

    def scores(name, qs, targets):
        gold = t.tensor(
            [toks[1].encode(" " + z, add_special_tokens=False)[0] for z in targets],
            device="cuda",
        )
        for mode in modes:
            tok = toks[int(mode == "native")]
            enc = tok(qs, add_special_tokens=False, padding=True, return_tensors="pt")
            z = mapped(mode, enc.input_ids.cuda())
            at = enc.attention_mask.sum(1, keepdim=True).cuda() - 1
            pred = t.cat(
                [
                    logits(1, z[i : i + 64], at[i : i + 64])[:, 0].argmax(-1)
                    for i in range(0, len(qs), 64)
                ]
            )
            out["scores"].setdefault(mode, {})[name] = (pred == gold).tolist()

    # Balanced shared answer sets from the original study.
    pools = stories["pools"]
    labs = []
    qs = []
    qa = []
    for f, a, pool in zip(forms, alt, pools):
        assert all(
            len(toks[1].encode(" " + w, add_special_tokens=False)) == 1 for w in pool
        )
        vals = pool * 10
        rng.shuffle(vals)
        labs.extend(vals)
        qs.extend(f.format(w) for w in ids_f)
        qa.extend(a.format(w) for w in ids_f)
    enc = toks[1](qs, add_special_tokens=False, padding=True, return_tensors="pt")
    z = chunks(1, enc.input_ids.cuda())
    at = enc.attention_mask.sum(1, keepdim=True).cuda() - 1
    gold = t.tensor(
        [toks[1].encode(" " + w, add_special_tokens=False)[0] for w in labs],
        device="cuda",
    )
    b, opt = trainable(1, len(L[1]) * 3 // 4, len(L[1]))
    opt.param_groups[0]["lr"] = 3e-5
    for i in range(160):
        ix = t.randint(1000, (125,), device="cuda")
        with t.autocast("cuda", dtype=t.bfloat16):
            loss = F.cross_entropy(logits(1, z[ix], at[ix])[:, 0], gold[ix])
        step(loss, b, opt)
    b.requires_grad_(False).bfloat16()
    del opt, b
    scores("facts", qs, labs)
    scores("facts_alt", qa, labs)
    print(
        src,
        dst,
        "facts",
        {k: sum(v["facts"]) for k, v in out["scores"].items()},
        flush=True,
    )
    reset()
    train = pairs[512:1536]
    test = pairs[1536:1792]
    wide = False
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
    x, y, at, lens = data(1, qs, ys)
    z = chunks(1, x)
    b, opt = trainable(1, cuts[1], cuts[1] + 2)
    for i in range(steps):
        ix = t.randint(len(x), (48,), device="cuda")
        with t.autocast("cuda", dtype=t.bfloat16):
            pred = logits(1, z[ix], at[ix])
            loss = F.cross_entropy(pred.flatten(0, 1), y[ix].flatten())
        step(loss, b, opt)
    b.requires_grad_(False).bfloat16()
    print(dst, "answerer", loss.item(), flush=True)
    del b, opt, z, pred
    for fmt in [0, 1]:
        qs = []
        ans = []
        for rule in range(4):
            for i, (a, v) in enumerate(test):
                qs.append(prompt(colors[i % 2], a, v, syms[ops.index(rule)], fmt))
                ans.append(solve(a, v, rule))
        for mode in modes:
            x, y, at, lens = data(int(mode == "native"), qs, ans)
            z = mapped(mode, x)
            pred = t.cat(
                [
                    logits(1, z[i : i + 48], at[i : i + 48]).argmax(-1)
                    for i in range(0, len(z), 48)
                ]
            )
            _, y, _, goldlens = data(1, qs, ans)
            assert t.equal(lens, goldlens)
            hit = pred == y
            out["scores"][mode]["op" + str(fmt)] = ((y == -100) | hit).all(1).tolist()
            out["scores"][mode]["digits" + str(fmt)] = (
                (hit | (t.arange(5, device="cuda") >= lens[:, None] - 1))
                .all(1)
                .tolist()
            )
    print(
        src,
        dst,
        "ops",
        {k: sum(v["op0"]) for k, v in out["scores"].items()},
        flush=True,
    )
    reset()
    order = list(range(24))
    rng.shuffle(order)
    prompts = [f"The story for {story_ids[i]} is:" for i in order]
    tok = toks[1]
    yy = tok([" " + v for v in stories["texts"]], add_special_tokens=False).input_ids
    pp = tok(prompts, add_special_tokens=False).input_ids
    assert len(yy) == 24 and len(set(map(len, pp))) == 1
    fullids = ids(1, [p + " " + s for p, s in zip(prompts, stories["texts"])])
    z = chunks(1, fullids)
    gold = t.full_like(fullids, -100)
    for i, (a, y) in enumerate(zip(pp, yy)):
        assert fullids[i, : len(a) + len(y)].tolist() == a + y
        gold[i, len(a) - 1 : len(a) + len(y)] = t.tensor(
            y + [tok.eos_token_id], device="cuda"
        )
    b, opt = trainable(1, cuts[1], len(L[1]))
    opt.param_groups[0]["lr"] = 3e-5
    for i in range(120):
        if i % 3 == 0:
            order = t.randperm(24, device="cuda").chunk(3)
        ix = order[i % 3]
        mask = gold[ix] != -100
        with t.autocast("cuda", dtype=t.bfloat16):
            h = norms[1](part(1, z[ix], cuts[1], len(L[1]))[mask])
            loss = F.cross_entropy(
                models[1].get_output_embeddings()(h).float(), gold[ix][mask]
            )
        step(loss, b, opt)
    b.requires_grad_(False).bfloat16()
    del b, opt
    for mode in modes:
        alive = list(range(24))
        prefix = [0] * 24
        exact = [False] * 24
        for n in range(max(map(len, yy)) + 1):
            if not alive:
                break
            txt = [
                prompts[i] + tok.decode(yy[i][:n], clean_up_tokenization_spaces=False)
                for i in alive
            ]
            enc = toks[int(mode == "native")](
                txt, add_special_tokens=False, padding=True, return_tensors="pt"
            )
            z = mapped(mode, enc.input_ids.cuda())
            pred = (
                logits(1, z, enc.attention_mask.sum(1, keepdim=True).cuda() - 1)[:, 0]
                .argmax(-1)
                .tolist()
            )
            keep = []
            for i, w in zip(alive, pred):
                if n == len(yy[i]):
                    exact[i] = w == tok.eos_token_id
                elif w == yy[i][n]:
                    prefix[i] += 1
                    keep.append(i)
            alive = keep
        out["scores"][mode].update(exact=exact, prefix=prefix)
    out["time"] = time.time() - start
    out["ops"] = ops
    assert out["digests"] == {k: digest(v) for k, v in maps.items()}
    return out


@app.local_entrypoint()
def main(rotation: bool=False):
    repos = json.load(open("../relations/sweep/models.json"))
    prose = [s for s, _ in json.load(open("../blind/passages.json"))]
    stories = dict(
        texts=Path("../recitation/texts.txt").read_text().strip().splitlines(),
        pools=json.load(open("../relations/result_1_mixed.json"))["pools"],
    )
    folder="review_runs/shared" if rotation else "shared"
    Path(folder).mkdir(exist_ok=True,parents=True)
    jobs = [
        (s, d, 91824, prose, repos, stories,200,rotation)
        for s, d in [("sm", "q3b"), ("sm", "q15"), ("q15", "sm"), ("q3b", "sm")]
        if not Path(f"{folder}/{s}_{d}.json").exists()
    ]
    for r in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERROR", repr(r))
            continue
        Path(f"{folder}/{r['src']}_{r['dst']}.json").write_text(json.dumps(r))
        print("saved", r["src"], r["dst"], r["time"], flush=True)

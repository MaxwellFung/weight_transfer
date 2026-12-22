import modal, json
from pathlib import Path

app = modal.App("conditional-aliases")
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
    rng = random.Random(3007)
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
    forms, alt = stories["forms"], stories["alt"]
    assert len(names) >= 200
    real = names[:100]
    alias = names[100:200]
    blocked = set(w.lower() for w in real + alias)
    texts = [s for s in prose if blocked.isdisjoint(re.findall("[a-z]+", s.lower()))][
        :1000
    ]
    anchors = [w for w in words if w not in blocked][:4000]
    cal = [
        colors[(i // 4) % 2] + ": " + forms[i % 4].format(w)
        for i, w in enumerate(anchors)
    ]
    x, y, e = collect(texts + cal)
    maps = {"full": fit(x, y), "static": fit(e, y), "shuffled": fit(x, y.roll(521, 0))}
    if rotation:
        from scaled_rotation import fit_rotation
        maps["rotation"] = fit_rotation(x, y)
    del x, y, e
    x, y, e = collect(texts)
    maps["prose"] = fit(x, y)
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

    rng = random.Random(seed)
    targets = [rng.sample(stories["pools"][0], 4) for _ in real]
    assert all(
        len(toks[1].encode(" " + w, add_special_tokens=False)) == 1
        for w in stories["pools"][0]
    )
    ix = list(range(100))
    rng.shuffle(ix)
    profiles = [ix, ix[37:] + ix[:37]]
    out.update(profiles=profiles, targets=targets, alias=alias, real=real)

    def prompt(c, n, f):
        return colors[c] + ": " + f.format(n)

    def arr(prompt_list, j):
        enc = toks[j](
            prompt_list, add_special_tokens=False, padding=True, return_tensors="pt"
        )
        return enc.input_ids.cuda(), enc.attention_mask.sum(1).cuda() - 1

    def head(z, at):
        h = part(1, z, cuts[1], len(L[1]))
        return (
            models[1]
            .get_output_embeddings()(norms[1](h[t.arange(len(h), device="cuda"), at]))
            .float()
        )

    def labels(txt):
        return t.tensor(
            [toks[1].encode(" " + w, add_special_tokens=False)[0] for w in txt],
            device="cuda",
        )

    # Receiver sees the same true name with either label, never the alias.
    records = [(c, i, r) for c in range(2) for i in range(100) for r in range(4)]
    x, at = arr([prompt(c, real[i], forms[r]) for c, i, r in records], 1)
    gold = labels([targets[i][r] for c, i, r in records])
    z = chunks(1, x)
    b, opt = trainable(1, len(L[1]) * 3 // 4, len(L[1]))
    opt.param_groups[0]["lr"] = 3e-5
    for _ in range(160):
        ix = t.randint(len(z), (100,), device="cuda")
        with t.autocast("cuda", dtype=t.bfloat16):
            loss = F.cross_entropy(head(z[ix], at[ix]), gold[ix])
        step(loss, b, opt)
    b.requires_grad_(False).bfloat16()
    del b, opt
    # Reader learns the two aliases from neutral sentences without geographic attributes.
    neutral = [
        "Agent {} is here.",
        "Agent {} sent a letter.",
        "Agent {} read a book.",
        "Agent {} called.",
        "Agent {} saw the cat.",
        "Agent {} had lunch.",
    ]
    rows = [(c, i, f) for c in range(2) for i in range(100) for f in neutral]
    xa, _ = arr([prompt(c, alias[i], f) for c, i, f in rows], 0)
    xb, _ = arr([prompt(c, real[profiles[c][i]], f) for c, i, f in rows], 0)
    mask = xa != xb
    assert (mask.sum(1) == 1).all()
    goal = chunks(0, xb).float()
    saved = copy.deepcopy(L[0][:3])
    b, opt = trainable(0, 0, 3)
    for _ in range(300):
        ix = t.randint(len(xa), (32,), device="cuda")
        with t.autocast("cuda", dtype=t.bfloat16):
            h = native(0, xa[ix]).float()
            loss = (
                (
                    (h - goal[ix]).square().sum(-1)
                    / goal[ix].square().sum(-1).clamp_min(1e-6)
                )
                * (1 + mask[ix] * 4)
            ).mean()
        step(loss, b, opt)
    b.requires_grad_(False).bfloat16()
    del b, opt
    gold = labels([targets[profiles[c][i]][r] for c, i, r in records])

    @t.no_grad()
    def evaluate(fmt):
        res = {}

        def test(name, qs, m="full"):
            j = int(m == "native")
            x, at = arr(qs, j)
            z = chunks(j, x) if m != "static" else lookup(x, 0)
            if j == 0:
                z = project(z, maps[m])
            pred = t.cat(
                [head(a, u).argmax(-1) for a, u in zip(z.split(64), at.split(64))]
            )
            res[name] = (pred == gold).tolist()
            if name == "full":
                res["wrong_relation"] = (
                    pred == gold.view(-1, 4).roll(1, 1).reshape(-1)
                ).tolist()
                res["wrong_team"] = (pred == gold.roll(400)).tolist()

        qa = [prompt(c, alias[i], fmt[r]) for c, i, r in records]
        qr = [prompt(c, real[profiles[c][i]], fmt[r]) for c, i, r in records]
        for m in maps:
            test(m, qa, m)
        test("native", qr, "native")
        test("alias_native", qa, "native")
        trained = L[0][:3]
        for i in range(3):
            L[0][i] = saved[i]
        test("untrained", qa)
        test("clean_bridge", qr)
        for i in range(3):
            L[0][i] = trained[i]
        return res

    for f, fmt in enumerate([forms, alt]):
        out["scores"][str(f)] = evaluate(fmt)
        print(
            src,
            dst,
            seed,
            f,
            {k: sum(v) for k, v in out["scores"][str(f)].items()},
            flush=True,
        )
    assert out["digests"] == {k: digest(v) for k, v in maps.items()}
    out["time"] = time.time() - start
    return out


@app.local_entrypoint()
def main(rotation: bool = False):
    repos = json.load(open("../relations/sweep/models.json"))
    prose = [s for s, _ in json.load(open("../blind/passages.json"))]
    study = json.load(open("../relations/result_1_geo.json"))
    data = {k: study[k] for k in ["forms", "alt", "pools"]}
    folder = Path("../rotation/aliases" if rotation else "aliases")
    folder.mkdir(exist_ok=True)
    jobs = [
        ("sm", d, k, prose, repos, data, 200, rotation)
        for k in [817, 833, 853]
        for d in ["q15", "q3b"]
        if not (folder / f"{d}_{k}.json").exists()
    ]
    for r in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERROR", repr(r))
            continue
        key = f"{r['dst']}_{r['seed']}"
        (folder / f"{key}.json").write_text(json.dumps(r))
        print("saved", key, r["time"], flush=True)

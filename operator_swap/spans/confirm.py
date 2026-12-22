import modal, json
from pathlib import Path

app = modal.App("operator-spans")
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
    image=img,
    volumes={root: vol},
    gpu="H100",
    memory=49152,
    cpu=4,
    timeout=1200,
    max_containers=6,
)
def run(tags, k, repos, prose, seed=13117, steps=128, lr=0.00005, replay=True):
    depths = [0.5, 0.5]
    import torch as t, torch.nn.functional as F, random, copy, time, itertools
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import snapshot_download

    t.manual_seed(seed)
    start = time.time()
    rng = random.Random(seed)
    models = []
    toks = []
    layers = []
    orig = []
    for tag, depth in zip(tags, depths):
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
        models.append(m)
        toks.append(tok)
        i = round(len(m.model.layers) * depth)
        layers.append(i)
        orig.append(m.model.layers[i])
    print(tags, layers, [m.config.hidden_size for m in models], flush=True)
    pairs = list(itertools.combinations(range(10, 100), 2))
    rng.shuffle(pairs)
    pairs = [(a, b) if rng.randrange(2) else (b, a) for a, b in pairs]
    test = pairs[:256]
    train = [pairs[256:768], pairs[768:1280]]

    def prompt(a, b, op="&&&"):
        return f"Evaluate {a} {op} {b}. Return only the integer result.\nAnswer:\n"

    def data(j, pairs, rule, op="&&&"):
        tok = toks[j]
        ps = [prompt(a, b, op) for a, b in pairs]
        ans = [
            str(b) + str(a)
            if rule == 0
            else str(a) + str(b)
            if rule == 1
            else str(a + b)
            for a, b in pairs
        ]
        xx = tok(ps, add_special_tokens=False).input_ids
        yy = tok(ans, add_special_tokens=False).input_ids
        assert len(set(map(len, xx))) == 1 and len(set(map(len, yy))) == 1, (
            j,
            ps[0],
            xx[0],
            ans[0],
            yy[0],
        )
        assert all(tok.decode(y) == a for y, a in zip(yy, ans))
        return t.tensor([x + y for x, y in zip(xx, yy)], device="cuda"), t.tensor(
            [y + [tok.eos_token_id] for y in yy], device="cuda"
        )

    sums = [(a, b) for a, b in pairs[1280:] if a + b >= 100][:96]
    # Fit the two block boundaries before learning, without &&& or its answers.
    anchors = prose[:512] + [
        prompt(a, b, op) for op in ["+", "-", "*", "/"] for a, b in pairs[1900:2156]
    ]
    # Matched control prompts never include target solutions.
    extra = [
        prompt(a, b) + str(rng.randrange(1000, 10000))
        for a, b in pairs[1320:1896]
        for _ in range(3)
    ]
    for i, (a, b) in enumerate(pairs[1320:1896]):
        for u in range(i * 3, i * 3 + 3):
            while extra[u][-4:] in (str(a) + str(b), str(b) + str(a)):
                extra[u] = prompt(a, b) + str(rng.randrange(1000, 10000))
    copytexts = []
    for i in range(1536):
        val = rng.randrange(100000, 1000000)
        copytexts.append(f"Repeat the number {val}.\nAnswer:\n{val}")
    # Calibration only. Hold out the invented symbol in the blind condition.
    blind = []
    additions = []
    for n, txt in enumerate(extra):
        a, b = pairs[1320 + n // 3]
        val = txt[-4:]
        while val.startswith(str(a + b)):
            val = str(rng.randrange(1000, 10000))
        additions.append(prompt(a, b, "+") + val)
        blind.append(
            prompt(a, b, ["###", "%%%", "^^^", "***", "@@@", "|||"][n % 6]) + txt[-4:]
        )
    assert all("&&&" not in z for z in blind + additions)
    alignments = {
        "template": extra,
        "joint": extra + additions,
        "blind": blind + additions,
    }
    L = [m.model.layers for m in models]
    norms = [m.model.norm for m in models]
    cuts = [
        {
            "one": i + 1,
            "four": i + 4,
            "eight": i + 8,
            "left2": len(l) - 2,
            "left1": len(l) - 1,
            "head": len(l),
        }
        for i, l in zip(layers, L)
    ]

    # head is after final normalization; every other cut uses raw residuals.
    @t.no_grad()
    def collect(anchors):
        xs = [[], []]
        ys = [{key: [] for key in cuts[0]} for _ in range(2)]
        with t.no_grad():
            for k in range(0, len(anchors), 64):
                a = anchors[k : k + 64]
                inds = []
                hs = []
                for j, (m, tok, i) in enumerate(zip(models, toks, layers)):
                    enc = tok(
                        a,
                        add_special_tokens=False,
                        padding=True,
                        return_offsets_mapping=True,
                        return_tensors="pt",
                        truncation=True,
                        max_length=40,
                    )
                    offs = enc.pop("offset_mapping").tolist()
                    inds.append(
                        {
                            (u, v): (u, p)
                            for u, row in enumerate(offs)
                            for p, (_, v) in enumerate(row)
                            if v
                        }
                    )
                    h = m.model(
                        **enc.to("cuda"), output_hidden_states=True, use_cache=False
                    ).hidden_states
                    hs.append(h)
                shared = sorted(inds[0].keys() & inds[1].keys())
                for j in range(2):
                    pos = tuple(map(list, zip(*(inds[j][v] for v in shared))))
                    x = hs[j][layers[j]][pos]
                    xs[j].append(x)
                    for key, idx in cuts[j].items():
                        ys[j][key].append(hs[j][idx][pos])
            X = list(map(t.cat, xs))
            Y = [{key: t.cat(z) for key, z in row.items()} for row in ys]
        return X, Y

    @t.no_grad()
    def fit(x, y, weighted=True):
        x = x.float()
        y = y.float()
        weight = (
            1 / (y.norm(dim=1, keepdim=True) + 1e-6)
            if weighted
            else t.ones_like(y[:, :1])
        )
        mass = weight.square() / weight.square().sum()
        a = (x * mass).sum(0)
        b = (y * mass).sum(0)
        x = (x - a) * weight
        y = (y - b) * weight
        g = x.T @ x
        g.diagonal().add_(g.diagonal().mean() * 1e-4)
        w = t.linalg.solve(g, x.T @ y)
        return lambda z: (z.float() @ w + (b - a @ w)).bfloat16()

    maps = [{}, {}]
    for mode, texts in alignments.items():
        x, y = collect(texts)
        for j in range(2):
            maps[j][mode] = (
                fit(x[1 - j], x[j]),
                {key: fit(y[j][key], y[1 - j][key]) for key in cuts[j]},
            )
        del x, y

    print(tags, k, "maps frozen", flush=True)

    def logits(j, x, n):
        m = models[j]
        h = m.model(input_ids=x, use_cache=False).last_hidden_state
        return m.lm_head(h[:, -n:]).float()

    def train_block(j, rule):
        m = models[j]
        blk = (
            copy.deepcopy(L[j][layers[j] : layers[j] + k]).float().requires_grad_(True)
        )
        for ii, v in enumerate(blk):
            L[j][layers[j] + ii] = v
        opt = t.optim.AdamW(blk.parameters(), lr=lr, weight_decay=0.0, fused=True)
        x, y = data(j, train[j], rule)
        if replay:
            controls = [
                (a, b) for a, b in pairs[2156:] if a + b >= 100 and (a, b) not in sums
            ][:512]
            assert len(controls) == 512
            cx, cy = data(j, controls, 2, "+")
        g = t.Generator(device="cuda").manual_seed(seed + 100 * j)
        for step in range(steps):
            if step % 16 == 0:
                order = t.randperm(len(x), generator=g, device="cuda").chunk(16)
            ix = order[step % 16]
            opt.zero_grad(set_to_none=True)
            with t.autocast("cuda", dtype=t.bfloat16):
                z = logits(j, x[ix], y.size(1))
                loss = F.cross_entropy(z.flatten(0, 1), y[ix].flatten())
                if replay:
                    cz = logits(j, cx[ix], cy.size(1))
                    loss = (
                        loss + F.cross_entropy(cz.flatten(0, 1), cy[ix].flatten())
                    ) / 2
            loss.backward()
            t.nn.utils.clip_grad_norm_(blk.parameters(), 1.0)
            opt.step()
        for ii, v in enumerate(saved[j]):
            L[j][layers[j] + ii] = v
        print(tags, depths, "train", j, rule, loss.item(), flush=True)
        return blk.requires_grad_(False).bfloat16()

    saved = [l[i : i + k] for l, i in zip(L, layers)]
    out = dict(
        tags=tags,
        k=k,
        seed=seed,
        steps=steps,
        lr=lr,
        test=test,
        sums=sums,
        train=train,
        cuts=cuts,
        entry=layers,
        scores={},
    )

    @t.no_grad()
    def part(j, start, end, x):
        net = models[j].model
        net.layers = L[j][start:end]
        net.norm = t.nn.Identity()
        try:
            return net(inputs_embeds=x, use_cache=False).last_hidden_state
        finally:
            net.layers = L[j]
            net.norm = norms[j]

    @t.no_grad()
    def cache(j, ds):
        x, y = ds
        return t.cat(
            [
                part(j, 0, layers[j], models[j].model.embed_tokens(xx))
                for xx in x.split(64)
            ]
        )

    tasks = [
        ("reverse", test, 0, "&&&"),
        ("forward", test, 1, "&&&"),
        ("addition", sums, 2, "+"),
    ]
    batches = {
        n: [data(j, ps, rule, op) for j in range(2)] for n, ps, rule, op in tasks
    }
    cached = {
        n: [cache(j, ds) for j, ds in enumerate(sets)] for n, sets in batches.items()
    }

    @t.no_grad()
    def evaluate(j, state):
        r = 1 - j
        results = {}
        for name, ds in batches.items():
            perf = {}
            for lo in range(0, len(ds[0][0]), 64):

                def score(q, h, key):
                    y = ds[q][1][lo : lo + 64]
                    pred = models[q].lm_head(h[:, -y.size(1) :]).argmax(-1)
                    hit = pred == y
                    perf.setdefault(key, []).extend(hit.tolist())

                def donor(x):
                    m = models[j].model
                    m.layers = L[j][layers[j] :]
                    try:
                        return m(
                            inputs_embeds=x, output_hidden_states=True, use_cache=False
                        ).hidden_states
                    finally:
                        m.layers = L[j]

                h = donor(cached[name][j][lo : lo + 64])
                score(j, h[-1], "native")
                for mode, (enter, leaves) in maps[j].items():
                    q = donor(enter(cached[name][r][lo : lo + 64]))
                    score(j, q[-1], mode + "_in")
                    for key, cut in cuts[j].items():
                        if cut < layers[j] + k:
                            continue
                        pos = cut - layers[j]
                        for leg, src in [("both", q[pos])]:
                            yy = leaves[key](src)
                            if key != "head":
                                yy = norms[r](part(r, cuts[r][key], None, yy))
                            score(r, yy, mode + "_" + key + "_" + leg)
            results[name] = perf
        out["scores"][tags[j] + "_" + state] = results
        print(
            tags,
            k,
            tags[j],
            state,
            {
                key: sum(all(row[:-1]) for row in rows)
                for key, rows in results["reverse"].items()
                if key.endswith(("both", "in", "native"))
            },
            flush=True,
        )

    for j in range(2):
        evaluate(j, "base")
        for rule, state in enumerate(["reverse", "forward"]):
            blk = train_block(j, rule)
            for ii, v in enumerate(blk):
                L[j][layers[j] + ii] = v
            evaluate(j, state)
            for ii, v in enumerate(saved[j]):
                L[j][layers[j] + ii] = v
            del blk
    out["time"] = time.time() - start
    return out


@app.local_entrypoint()
def main():
    Path("confirm").mkdir(exist_ok=True)
    repos = json.loads(Path("../../relations/sweep/models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../../blind/passages.json").read_text())]
    jobs = [
        (tags, k, repos, prose, seed)
        for tags in [["q3b", "sm"]]
        for seed in [14077, 22059]
        for k in [1, 4, 8]
        if not Path(f"confirm/{tags[0]}_{k}_{seed}.json").exists()
    ]
    for r in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERROR", repr(r))
            continue
        key = f"{r['tags'][0]}_{r['k']}_{r['seed']}"
        Path("confirm/" + key + ".json").write_text(json.dumps(r))
        print("saved", key, flush=True)

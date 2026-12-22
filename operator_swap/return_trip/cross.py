import modal, json
from pathlib import Path

app = modal.App("operator-roundtrip")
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
def run(tags, depths, repos, prose, seed=13117, steps=128, lr=0.00015, replay=False):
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
        i = round(len(m.model.layers) * depth) - 1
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
    extra = []
    for a, b in pairs[1320:1896]:
        for _ in range(3):
            z = str(rng.randrange(1000, 10000))
            while z in (str(a) + str(b), str(b) + str(a)):
                z = str(rng.randrange(1000, 10000))
            extra.append(prompt(a, b) + z)

    # Two passes over exactly the same anchors to isolate the post-training control.
    @t.no_grad()
    def collect(anchors):
        xs = [[], []]
        ys = [[], []]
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
                    hs.append((h[i], h[i + 1]))
                shared = sorted(inds[0].keys() & inds[1].keys())
                for j in range(2):
                    pos = tuple(map(list, zip(*(inds[j][v] for v in shared))))
                    x, y = [v[pos].float() for v in hs[j]]
                    xs[j].append(x)
                    ys[j].append(y)
            X = list(map(t.cat, xs))
            Y = list(map(t.cat, ys))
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

    X, Y = collect(anchors)
    U, V = collect(extra)
    maps = {}
    for r in [0, 1]:
        d = 1 - r
        maps[r] = {
            "original": (fit(X[r], X[d], False), fit(Y[d], Y[r], False)),
            "weighted": (fit(X[r], X[d]), fit(Y[d], Y[r])),
            "template": (fit(U[r], U[d]), fit(V[d], V[r])),
        }
    print(tags, depths, seed, "frozen", flush=True)

    def logits(j, x, n):
        m = models[j]
        h = m.model(input_ids=x, use_cache=False).last_hidden_state
        return m.lm_head(h[:, -n:]).float()

    def train_block(j, rule):
        m = models[j]
        blk = copy.deepcopy(orig[j]).float().requires_grad_(True)
        m.model.layers[layers[j]] = blk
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
        m.model.layers[layers[j]] = orig[j]
        print(tags, depths, "train", j, rule, loss.item(), flush=True)
        return blk.requires_grad_(False).bfloat16()

    out = dict(
        eos=[tok.eos_token_id for tok in toks],
        eos_text=[tok.eos_token for tok in toks],
        tags=tags,
        depths=depths,
        blocks=[i + 1 for i in layers],
        seed=seed,
        steps=steps,
        lr=lr,
        test=test,
        train=train,
        sums=sums,
        anchors=len(X[0]),
        scores={},
    )

    out["replay"] = replay
    alternate = [train_block(j, 1) for j in [0, 1]]
    L = [m.model.layers for m in models]
    norms = [m.model.norm for m in models]
    for j in [0, 1]:
        L[j][layers[j]] = alternate[j]
    _, other = collect(extra)
    maps = {
        r: {"other": (maps[r]["template"][0], fit(other[1 - r], other[r]))}
        for r in [0, 1]
    }
    for j in [0, 1]:
        L[j][layers[j]] = orig[j]
    trained = [train_block(j, 0) for j in [0, 1]]
    for j in [0, 1]:
        L[j][layers[j]] = trained[j]
    _, after = collect(extra)
    for r in [0, 1]:
        d = 1 - r
        maps[r]["informed"] = (maps[r]["other"][0], fit(after[d], after[r]))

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
    def check(r, ds):
        d = 1 - r
        results = {}
        for lo in range(0, len(ds[0][0]), 64):

            def read(j, z, k):
                h = part(j, layers[j] + 1, None, z)
                y = ds[j][1][lo : lo + 64]
                h = norms[j](h[:, -y.size(1) :])
                pred = models[j].lm_head(h).argmax(-1)
                results.setdefault(k, []).extend((pred == y).tolist())

            native = []
            for j in [0, 1]:
                x = models[j].model.embed_tokens(ds[j][0][lo : lo + 64])
                native.append(part(j, 0, layers[j], x))

            def block(j, x):
                return part(j, layers[j], layers[j] + 1, x)

            z = block(d, native[d])
            read(d, z, "native")
            for mode, (enter, leave) in maps[r].items():
                q = block(d, enter(native[r]))
                read(d, q, mode + "_input")
                read(r, leave(z), mode + "_output")
                read(r, leave(q), mode + "_both")
                if mode in ("other", "informed"):
                    L[d][layers[d]] = alternate[d]
                    read(r, leave(block(d, native[d])), mode + "_output_forwardblock")
                    read(
                        r,
                        leave(block(d, enter(native[r]))),
                        mode + "_both_forwardblock",
                    )
                    L[d][layers[d]] = orig[d]
                    read(r, leave(block(d, native[d])), mode + "_output_untrained")
                    read(r, leave(block(d, enter(native[r]))), mode + "_both_untrained")
                    L[d][layers[d]] = trained[d]
        return results

    for r in [0, 1]:
        s = tags[1 - r] + "_to_" + tags[r]
        out["scores"][s] = {}
        for name, ds in [
            ("reverse", [data(j, test, 0) for j in [0, 1]]),
            ("forward", [data(j, test, 1) for j in [0, 1]]),
            ("addition", [data(j, sums, 2, "+") for j in [0, 1]]),
        ]:
            results = check(r, ds)
            out["scores"][s][name] = results
            print(
                s,
                depths,
                seed,
                name,
                {k: sum(all(w[:-1]) for w in rows) for k, rows in results.items()},
                flush=True,
            )
    out["seconds"] = time.time() - start
    return out


@app.local_entrypoint()
def main():
    Path("cross").mkdir(exist_ok=True)
    repos = json.loads(Path("../../relations/sweep/models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../../blind/passages.json").read_text())]
    jobs = [
        (tags, [depth, depth], repos, prose, seed, 128, 0.00015, True)
        for tags in [["q3b", "sm"], ["q15", "sm"]]
        for depth, seed in [(0.5, 13117), (0.5, 13342), (0.75, 13117)]
        if not Path(f"cross/{tags[0]}_{int(depth * 100)}_{seed}.json").exists()
    ]
    for r in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERROR", repr(r))
            continue
        key = f"{r['tags'][0]}_{int(r['depths'][0] * 100)}_{r['seed']}"
        Path("cross/" + key + ".json").write_text(json.dumps(r))
        print("saved", key, flush=True)

import modal, json
from pathlib import Path

app = modal.App("crossed-skills")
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
    timeout=850,
    max_containers=6,
)
def run(src, dst, seed, prose, repos, idx, steps=200):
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

    maps = {}
    for name, texts in [
        ("prose", prose[:900]),
        ("generic", questions(["+", "-", "*", "/"], 0) + prose[:512]),
        ("template", questions(syms, 0)),
    ]:
        x, y, e = collect(texts)
        maps[name] = fit(x, y)
        if name == "template":
            maps["static"] = fit(e, y)
            maps["shuffle"] = fit(x, y.roll(367, 0))
        del x, y, e
    print(src, dst, seed, "frozen", flush=True)

    # Generate decoder, rule labels only now.
    def digest(m):
        return hashlib.sha256(
            b"".join(z.cpu().contiguous().numpy().tobytes() for z in m)
        ).hexdigest()

    frozen = {k: digest(v) for k, v in maps.items()}
    codes = []
    for k in [81937, 82013, 82051]:
        al = list("123456789")
        random.Random(k).shuffle(al)
        codes.append(["".join(al[i:] + al[:i]) for i in (0, 4)])
    alpha = codes[seed]
    tables = [str.maketrans("123456789", v) for v in alpha]

    def decode(a, c):
        return int(str(a).translate(tables[c]))

    ops = [(i + idx) % 4 for i in [1, 3, 2, 0]]
    rng = random.Random(1257)
    t.manual_seed(491 + seed)

    def solve(a, b, r):
        x = str(a)
        y = str(b)
        return [y + x, x[0] + y[0] + x[1] + y[1], str(a + b), str(abs(a - b))][r]

    used = {tuple(sorted(x)) for x in anchors}
    evalpairs = []
    for a, b in pairs[512:]:
        group = {tuple(sorted((a, b)))} | {
            tuple(
                sorted(
                    int(str(x).translate(str.maketrans("123456789", v))) for x in (a, b)
                )
            )
            for code in codes
            for v in code
        }
        if not group & used:
            used.update(group)
            evalpairs.append((a, b))
        if len(evalpairs) == 128:
            break
    assert len(evalpairs) == 128
    rest = [p for p in pairs if tuple(sorted(p)) not in used]
    train = rest[:1024]
    assert len(train) == 1024

    # Fit a per-position digit probe on calibration text before any weights change.
    def digitpos(x):
        dig = t.tensor(
            [toks[0].encode(str(d), add_special_tokens=False)[0] for d in range(1, 10)],
            device="cuda",
        )
        hit = t.isin(x, dig)
        assert (hit.sum(1) == 4).all()
        return hit

    # Source task only: coded values in lists. Match the source's own clean midpoint.
    def ids(j, txt):
        return toks[j](
            txt, add_special_tokens=False, padding=True, return_tensors="pt"
        ).input_ids.cuda()

    def native(j, x):
        return part(j, x, 0, cuts[j], True)

    def chunks(j, x):
        return t.cat([native(j, xx) for xx in x.split(64)])

    ax = ids(
        0,
        [
            prompt(c, a, b, syms[i % 4])
            for i, (a, b) in enumerate(anchors)
            for c in colors
        ],
    )
    examples = chunks(0, ax)[digitpos(ax)].reshape(len(ax), 4, -1).float()
    examples = F.normalize(examples, dim=-1)
    labels = t.tensor(
        [[int(i) - 1 for i in str(a) + str(b)] for a, b in anchors for c in colors],
        device="cuda",
    )
    proto = F.normalize(
        t.einsum("nkd,nkv->kvd", examples, F.one_hot(labels, 9).float()), dim=-1
    )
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
    xa = ids(0, aa)
    xb = ids(0, bb)
    assert xa.shape == xb.shape
    target = chunks(0, xb)
    mask = xa != xb
    assert mask.sum(1).max() <= 4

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
    for i in range(steps):
        ix = t.randint(len(xa), (32,), device="cuda")
        with t.autocast("cuda", dtype=t.bfloat16):
            h = native(0, xa[ix]).float()
            goal = target[ix].float()
            dist = (h - goal).square().sum(-1) / goal.square().sum(-1).clamp_min(1e-6)
            loss = (dist * (1 + mask[ix] * 4)).mean()
        step(loss, b, opt)
    b.requires_grad_(False).bfloat16()
    del opt, b
    print(src, "reader", len(aa), loss.item(), flush=True)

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

    def checksum(mm):
        return hashlib.sha256(
            b"".join(
                z.detach().cpu().view(t.uint8).numpy().tobytes()
                for z in mm.parameters()
            )
        ).hexdigest()

    reader_digest = checksum(L[0][:3])
    rng = random.Random(45)
    t.manual_seed(479 + idx)
    wide = False
    qs = []
    ys = []
    for i, (a, v) in enumerate(train):
        for posidx, sym in enumerate(syms):
            qs.append(
                prompt(
                    colors[rng.randrange(2)],
                    a,
                    v,
                    sym,
                    rng.choice([0, 2, 3]) if wide else 0,
                )
            )
            ys.append(solve(a, v, ops[posidx]))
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
        reader_digest=reader_digest,
        answerer_digest=checksum(L[1][cuts[1] : cuts[1] + 2]),
        idx=idx,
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
            pack = data(1, q, ans)
            read(name, 1, chunks(1, pack[0]), pack)
        pack = data(0, enc, ans)
        z = chunks(0, pack[0])
        read("hybrid", 1, project(z, maps["template"]), pack)
        with_digits = pack[0].clone()
        pre = t.arange(with_digits.shape[1], device="cuda")[None, :] <= pack[2][:, :1]
        with_digits[~pre] = toks[0].pad_token_id
        h = z[digitpos(with_digits)].reshape(len(enc), 4, -1).float()
        decoded = (
            t.einsum("nkd,kvd->nkv", F.normalize(h, dim=-1), proto).argmax(-1) + 1
        ).tolist()
        text = []
        for i, (a, b, c, d) in enumerate(decoded):
            text.append(
                prompt(
                    colors[i % 2],
                    10 * a + b,
                    10 * c + d,
                    syms[ops.index(i // 256)],
                    fmt,
                )
            )
        reconstructed = data(1, text, ans)
        read("text", 1, chunks(1, reconstructed[0]), reconstructed)
        results["recovered"] = [p == q for p, q in zip(text, clean)]
        wrong = data(0, swapped, ans)
        read("wrong_code", 1, project(chunks(0, wrong[0]), maps["template"]), wrong)
        # Only change the symbol, keep the expected answers unchanged.
        sy = [
            prompt(
                colors[i % 2],
                *evalpairs[(i // 2) % 128],
                syms[ops.index((i // 256 + 1) % 4)],
                fmt,
            )
            for i in range(len(enc))
        ]
        wp = data(0, sy, ans)
        read("wrong_operator", 1, project(chunks(0, wp[0]), maps["template"]), wp)
        return results

    for fmt in [0, 1]:
        out["scores"][str(fmt)] = evaluate(fmt)
    assert frozen == {k: digest(v) for k, v in maps.items()}
    out["time"] = time.time() - start
    return out


@app.local_entrypoint()
def main():
    repos = json.load(open("../relations/sweep/models.json"))
    prose = [s for s, _ in json.load(open("../blind/passages.json"))]
    Path("cross").mkdir(exist_ok=True)
    jobs = [
        ("sm", "q3b", i, prose, repos, j)
        for i in range(3)
        for j in range(3)
        if not Path(f"cross/{i}_{j}.json").exists()
    ]
    for r in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERROR", repr(r))
            continue
        key = f"{r['seed']}_{r['idx']}"
        Path(f"cross/{key}.json").write_text(json.dumps(r))
        print("saved", key, r["time"], flush=True)

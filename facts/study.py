import modal, json
from pathlib import Path

app = modal.App("half-recitation")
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
    memory=32768,
    cpu=3,
    timeout=1800,
    max_containers=6,
)
def run(direction, shift, prose, docs, texts, lr=3e-5, steps=120, fact_rows=None, fact_forms=None, independent_ids=None, banks=None, audit=False, compare_rotation=False):
    import torch, random, time, re
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import snapshot_download

    start = time.monotonic()
    repos = [
        ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
        (
            "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "31b70e2e869a7173562077fd711b654946d38674",
        ),
    ][::direction]
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    models = []
    toks = []
    for repo, rev in repos:
        path = snapshot_download(repo, revision=rev, local_files_only=True)
        t = AutoTokenizer.from_pretrained(path, padding_side="left")
        if t.pad_token is None:
            t.pad_token = t.eos_token
        toks.append(t)
        models.append(
            AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
            .cuda()
            .eval()
            .requires_grad_(False)
        )

    import hashlib

    t = torch
    t.set_grad_enabled(False)
    depth = 2
    D, R = models
    dt, rt = toks

    def vocab(tok):
        return {z[1:] for z in tok.get_vocab() if re.fullmatch("Ġ[a-z]{4,10}", z)}

    names = sorted(vocab(dt) & vocab(rt))
    random.Random(82013).shuffle(names)
    excluded = set(re.findall("[a-z]+", " ".join(texts).lower()))
    keys = [w for w in names if w not in excluded][:24]
    subjects = {row["subject"].lower() for row in fact_rows or []}
    anc = [w for w in names if w not in keys and w not in subjects][:4000]
    forms = ["The story for {} is:", "Read the story for {}:"]
    assert len(set(keys + anc)) == 4024
    if fact_rows is None:
        for tok in toks:
            assert (
                len(
                    {
                        len(tok.encode(forms[0].format(w), add_special_tokens=False))
                        for w in keys + anc
                    }
                )
                == 1
            )
    def anchor(j):
        if fact_rows is not None:
            return fact_forms[j % len(fact_forms)].format(anc[j].capitalize())
        return forms[0].format(anc[j])

    print(
        "begin",
        direction,
        shift,
        [tok.tokenize(forms[0].format(keys[0])) for tok in toks],
        flush=True,
    )
    layers = [m.model.layers for m in models]
    norms = [m.model.norm for m in models]
    ns = [len(l) for l in layers]
    cuts = [n0 * depth // 4 if depth <= 3 else n0 - 3 for n0 in ns]
    for i, m in enumerate(models):
        m.model.layers = layers[i][: cuts[i]]
        m.model.norm = t.nn.Identity()
    print("depth", direction, cuts, flush=True)

    def lower(i, strings, limit=64):
        tok = toks[i]
        enc = tok(
            strings,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=True,
            max_length=limit,
        )
        offs = enc.pop("offset_mapping").tolist()
        enc = enc.to("cuda")
        pos = (enc.attention_mask.cumsum(1) - 1).clamp_min(0)
        x = models[i].model(**enc, position_ids=pos, use_cache=False).last_hidden_state
        return x, offs, enc.input_ids

    def align(strings):
        d, do, ids = lower(0, strings)
        r, ro, _ = lower(1, strings)
        ii = []
        jj = []
        for i, (a, b) in enumerate(zip(do, ro)):
            look = {v: k for k, (u, v) in enumerate(b) if v > 0}
            for j, (u, v) in enumerate(a):
                if v in look:
                    ii.append((i, j))
                    jj.append((i, look[v]))
        return d, r, ids, tuple(map(list, zip(*ii))), tuple(map(list, zip(*jj)))

    blocked = set(keys)
    prose = [p for p in prose if blocked.isdisjoint(re.findall("[a-z]+", p.lower()))]
    xs = []
    ys = []
    sh = []
    for k in range(0, 4000, 128):
        strings = [anchor(j) for j in range(k, min(k + 128, len(anc)))]
        d, r, _, ii, jj = align(strings)
        xs.append(r[jj])
        ys.append(d[ii])
        sh.append(d.roll(len(fact_forms) if fact_rows else 1, 0)[ii])
    nt = sum(len(v) for v in xs)
    for k in range(0, 768, 64):
        d, r, _, ii, jj = align(prose[k : k + 64])
        xs.append(r[jj])
        ys.append(d[ii])
        sh.append(d[ii])

    def bridge(x, y):
        x = x.float()
        y = y.float()
        weight = 1 / (y.norm(dim=1, keepdim=True) + 1e-6)
        mass = weight.square() / weight.square().sum()
        a = (mass * x).sum(0)
        b = (mass * y).sum(0)
        x = (x - a) * weight
        y = (y - b) * weight
        xy = x.T @ y
        g = x.T @ x
        g.diagonal().add_(g.diagonal().mean() * 1e-4)
        w = t.linalg.solve(g, xy)
        return w, b - a @ w

    x = t.cat(xs)
    y = t.cat(ys)
    maps = {
        "matched": bridge(x, y),
        "wrong": bridge(x, t.cat(sh)),
        "prose": bridge(x[nt:], y[nt:]),
    }
    rotation_info = {}
    if compare_rotation:
        def rotation(source, target, name):
            source = source.float()
            target = target.float()
            mean_source = source.mean(0)
            mean_target = target.mean(0)
            source = source - mean_source
            target = target - mean_target
            scale = target.norm() / source.norm()
            # CPU float64 SVD avoids approximate CUDA solvers. Row-vector convention.
            cross = (source.T @ target).cpu().double()
            u, singular, vh = t.linalg.svd(cross, full_matrices=False)
            matrix = (u @ vh).to(source) * scale
            rotation_info[name] = dict(scale=scale.item(), shape=list(matrix.shape),
                                       singular_min=singular[-1].item())
            return matrix, mean_target - mean_source @ matrix
        maps["rotation"] = rotation(x, y, "matched")
        maps["rotation_wrong"] = rotation(x, t.cat(sh), "wrong")
    else:
        # Additional context calibration on unrelated text with the same title format.
        gx = []
        gy = []
        for k in range(0, 2048, 64):
            d, r, _, ii, jj = align(
                [anchor(j) + " " + prose[j] for j in range(k, k + 64)]
            )
            gx.append(r[jj])
            gy.append(d[ii])
        maps["context"] = bridge(t.cat(gx), t.cat(gy))

    def digest(z):
        return hashlib.sha256(
            z.contiguous().view(t.uint8).cpu().numpy().tobytes()
        ).hexdigest()

    print("Frozen", direction, shift, nt, len(x), flush=True)
    order = list(range(24))
    random.Random(131769).shuffle(order)
    labels = [keys[order[(i + shift) % 24]] for i in range(24)]
    prompts = [forms[0].format(w) for w in labels]
    targets = [" " + v for v in texts]

    if fact_rows is not None:
        prompts = [row["prompt"] for row in fact_rows]
        targets = [" " + row["answer"] for row in fact_rows]

    def encode(tok, ss):
        return tok(ss, add_special_tokens=False).input_ids

    pp = encode(dt, prompts)
    yy = encode(dt, targets)
    full = encode(dt, [p + v for p, v in zip(prompts, targets)])
    assert all(p + y == z for p, y, z in zip(pp, yy, full))
    assert all(
        dt.decode(y, clean_up_tokenization_spaces=False) == v
        for y, v in zip(yy, targets)
    )
    eos = dt.eos_token_id

    def pad(seq, tok):
        ll = t.tensor([len(x) for x in seq], device="cuda")
        width = int(ll.max())
        return t.tensor(
            [x + [tok.pad_token_id] * (width - len(x)) for x in seq], device="cuda"
        ), ll

    def bottom(i, ids):
        return models[i].model(input_ids=ids, use_cache=False).last_hidden_state

    trainids, length = pad(full, dt)
    cached = t.cat([bottom(0, batch) for batch in trainids.split(48)])
    truth = t.full_like(trainids, -100)
    for i, (p, y) in enumerate(zip(pp, yy)):
        truth[i, len(p) - 1 : len(p) + len(y)] = t.tensor(y + [eos], device="cuda")
    d, r, proseids, ii, jj = align(docs)
    keep = [q for q, (i, j) in enumerate(zip(*ii)) if 4 <= j < 63 and jj[1][q] < 63]

    def subset(ix):
        return tuple([z[q] for q in keep] for z in ix)

    di, ri = subset(ii), subset(jj)
    target = proseids[di[0], [q + 1 for q in di[1]]]
    low = layers[0][: cuts[0]]
    high = layers[0][cuts[0] :]
    D.model.layers = high
    D.model.norm = norms[0]
    params = list(high.float().parameters())
    for p in params:
        p.requires_grad_(True)

    def top(z, ix):
        with t.autocast("cuda", dtype=t.bfloat16):
            h = D.model(inputs_embeds=z, use_cache=False).last_hidden_state
            return D.lm_head(h[ix]).float()

    def transform(k, h):
        w, b = maps[k]
        return (h.float() @ w + b).bfloat16()

    def native_bottom(ids):
        D.model.layers = low
        D.model.norm = t.nn.Identity()
        h = bottom(0, ids)
        D.model.layers = high
        D.model.norm = norms[0]
        return h

    def predict(k, ss):
        tok = dt if k == "native" else rt
        ids, ll = pad(encode(tok, ss), tok)
        h = native_bottom(ids) if k == "native" else transform(k, bottom(1, ids))
        return top(h, (t.arange(len(ss), device="cuda"), ll - 1))

    def greedy(k, cues, cap):
        seq = [[] for _ in cues]
        ended = [False] * len(cues)
        for j in range(cap):
            active = [i for i in range(len(cues)) if not ended[i]]
            if not active:
                break
            ss = [
                cues[i] + dt.decode(seq[i], clean_up_tokenization_spaces=False)
                for i in active
            ]
            nxt = predict(k, ss).argmax(1).tolist()
            for i, a in zip(active, nxt):
                if a == eos:
                    ended[i] = True
                else:
                    seq[i].append(a)
        return [
            dict(
                ids=v, stop=stop, text=dt.decode(v, clean_up_tokenization_spaces=False)
            )
            for v, stop in zip(seq, ended)
        ]

    def teacher(k):
        # Re-encode the actual prefix in the reader's tokenizer at every boundary.
        todo = [(i, j) for i, y in enumerate(yy) for j in range(len(y) + 1)]
        todo.sort(key=lambda v: v[1])
        pred = [[] for _ in yy]
        for q in range(0, len(todo), 48):
            rows = todo[q : q + 48]
            ss = [
                prompts[i] + dt.decode(yy[i][:j], clean_up_tokenization_spaces=False)
                for i, j in rows
            ]
            logits = predict(k, ss)
            for (i, j), a in zip(rows, logits.argmax(1).tolist()):
                assert len(pred[i]) == j
                pred[i].append(a)
        return pred

    def prose_score(k):
        z = top(d, di) if k == "native" else top(transform(k, r), ri)
        return F.cross_entropy(z, target).item()

    methods = ["native", "matched", "wrong", "prose", "context"]
    if compare_rotation:
        methods = ["native", "matched", "rotation", "rotation_wrong"]
    if banks is not None:
        baseline = [p.detach().to(t.bfloat16).clone() for p in params]
        results = []
        for bank_id, countries, n_scored in banks:
            for p, original in zip(params, baseline):
                p.copy_(original)
            attribute_task = "attribute" in fact_rows[0]
            stride = 40 if attribute_task else 3
            ids = [stride*c+j for c in countries for j in range(stride)]
            fit_ids = [i for i in ids if not attribute_task or fact_rows[i]["form"] < 2]
            indices = t.tensor(fit_ids, device="cuda")
            opt = t.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
            rng = t.Generator(device="cuda").manual_seed(7758 + bank_id)
            for step in range(steps):
                n_batches = len(fit_ids) // 8
                if step % n_batches == 0:
                    batches = indices[t.randperm(len(fit_ids), generator=rng, device="cuda")].split(8)
                batch = batches[step % n_batches]
                with t.enable_grad():
                    opt.zero_grad(set_to_none=True)
                    gold = truth[batch]
                    mask = gold != -100
                    loss = F.cross_entropy(top(cached[batch], mask), gold[mask])
                    loss.backward()
                    t.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
            opt.zero_grad(set_to_none=True)
            del opt
            if audit:
                probes = []
                for i in ids:
                    row = fact_rows[i]
                    if row["form"] != 0:
                        continue
                    name, attr = row["subject"], row["attribute"]
                    other = fact_rows[i + (5 if (i//5)%2 == 0 else -5)]["attribute"]
                    probes.extend((i, kind, cue) for kind, cue in [
                        ("heldout", prompts[i+2]), ("subject", name + "?"),
                        ("attribute", attr + "?"), ("keywords", name + ", " + attr + "?"),
                        ("requested_first", f"For {name}, name its {attr} rather than its {other}."),
                        ("requested_last", f"For {name}, rather than its {other}, name its {attr}."),
                    ])
                cues = [cue for _, _, cue in probes]
                cap = max(len(yy[i]) for i in ids) + 8
                preds = {method: [r for j in range(0, len(cues), 48)
                                  for r in greedy(method, cues[j:j+48], cap)]
                         for method in (methods if compare_rotation else ["native", "matched", "wrong", "prose"])}
                results.append(dict(bank=bank_id, probes=probes, preds=preds))
                continue
            preds = {method: greedy(method, [prompts[i] for i in ids],
                                    max(len(yy[i]) for i in ids) + 8)
                     for method in (methods if compare_rotation else ["native", "matched", "wrong"])}
            results.append(dict(bank=bank_id, countries=countries, n_scored=n_scored, preds=preds))
        return dict(direction=direction, banks=results, steps=steps, rotation_info=rotation_info,
                    matched_map=[digest(v) for v in maps["matched"]])

    if independent_ids is not None:
        # Only this short answer is trained. Restore pretrained parameters and
        # start a fresh optimizer before every independent fit.
        baseline = [p.detach().to(t.bfloat16).clone() for p in params]
        rows = []
        for i in independent_ids:
            assert i % 3 != 2
            for p, original in zip(params, baseline):
                p.copy_(original)
            opt = t.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
            mask = truth[i:i+1] != -100
            for _ in range(steps):
                with t.enable_grad():
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(top(cached[i:i+1], mask), truth[i:i+1][mask])
                    loss.backward()
                    t.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
            opt.zero_grad(set_to_none=True)
            del opt
            # Same question form and different assigned answer. Use one nearby
            # name and one from a different prefix family.
            country, relation = divmod(i, 3)
            foils = []
            for start_offset in [1, 250]:
                for offset in range(start_offset, start_offset + 500):
                    j = ((country + offset) % 500) * 3 + relation
                    if targets[j] != targets[i] and j not in foils:
                        foils.append(j)
                        break
            probes = [i, *foils, country*3 + 1-relation]
            gold = yy[i] + [eos]
            prefixes = [dt.decode(gold[:j], clean_up_tokenization_spaces=False) for j in range(len(gold))]
            ss = [prompts[j]+prefix for j in probes for prefix in prefixes]
            checks = {}
            for method in ["native", "matched", "wrong"]:
                next_ids = predict(method, ss).argmax(1).reshape(len(probes), -1)
                checks[method] = (next_ids == t.tensor(gold, device="cuda")).all(dim=1).tolist()
            rows.append(dict(index=i, probes=probes, exact=checks))
        return dict(direction=direction, rows=rows, steps=steps,
                    matched_map=[digest(v) for v in maps["matched"]])

    large = len(prompts) > 24
    if large and not compare_rotation:
        methods = ["native", "matched", "wrong"]
    batch_size = 32 if large else 8
    n_batches = (len(prompts) + batch_size - 1) // batch_size
    out = dict(
        direction=direction,
        shift=shift,
        cuts=cuts,
        repos=repos,
        params=sum(p.numel() for p in params),
        steps=steps,
        lr=lr,
        prompts=prompts,
        targets=targets,
        yy=yy,
        eos=eos,
        rotation_info=rotation_info,
        maps={k: [digest(w), digest(b)] for k, (w, b) in maps.items()},
        pre={},
        post={},
        trace={},
    )
    for k in methods:
        out["pre"][k] = dict(
            nll=prose_score(k), first=[a for i in range(0, len(prompts), 48) for a in predict(k, prompts[i:i+48]).argmax(1).tolist()]
        )
    opt = t.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
    gen = t.Generator(device="cuda").manual_seed(7758)
    for step in range(steps):
        if step % n_batches == 0:
            batches = t.randperm(len(prompts), device="cuda", generator=gen).split(batch_size)
        ix = batches[step % n_batches]
        with t.enable_grad():
            opt.zero_grad(set_to_none=True)
            gold = truth[ix]
            mask = gold != -100
            loss = F.cross_entropy(top(cached[ix], mask), gold[mask])
            loss.backward()
            t.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        if step + 1 in [30, 60, 90, 120, steps]:
            hits = []
            for v in range(0, 24, 4):
                mask = truth[v : v + 4] != -100
                hits.append(
                    (
                        top(cached[v : v + 4], mask).argmax(1) == truth[v : v + 4][mask]
                    ).float()
                )
            out["trace"][step + 1] = t.cat(hits).mean().item()
            print(direction, shift, step + 1, out["trace"][step + 1], flush=True)
    opt.zero_grad(set_to_none=True)
    del opt
    cap = max(map(len, yy)) + 8
    out["cap"] = cap
    for k in methods:
        seq = [row for i in range(0, len(prompts), 64) for row in greedy(k, prompts[i:i+64], cap)]
        out["post"][k] = dict(nll=prose_score(k), greedy=seq, teacher=teacher(k))
        print(
            direction,
            shift,
            k,
            sum(a["stop"] and a["text"] == b for a, b in zip(seq, targets)),
            sum(a["text"] in targets for a in seq),
            flush=True,
        )
    out["time"] = time.monotonic() - start
    return out


@app.local_entrypoint()
def main(shifts: str = "0,7", steps: int = 120):
    docs = json.loads(Path("../inputs/eval_text.json").read_text())
    prose = [s for s, _ in json.loads(Path("../inputs/passages.json").read_text())]
    texts = Path("../inputs/texts.txt").read_text().strip().splitlines()
    for r in run.starmap(
        [
            (d, int(s), prose, docs, texts, 3e-5, steps)
            for s in shifts.split(",")
            for d in (1, -1)
        ],
        order_outputs=False,
    ):
        Path(f"result_{r['direction']}_{r['shift']}_{steps}.json").write_text(
            json.dumps(r)
        )
        print("done", r["direction"], r["shift"], r["time"])

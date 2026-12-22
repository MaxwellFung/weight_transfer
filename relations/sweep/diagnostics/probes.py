import modal, json
from pathlib import Path

app = modal.App("fact-handoff-probes")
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
def run(direction, repos, prose, repeat=False, n=1000, lr=3e-5, steps=160):
    import torch as t, random, time, re, hashlib, gc
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import snapshot_download

    start = time.monotonic()
    kind = "mixed"
    depth = 2
    t.manual_seed(42)
    t.set_grad_enabled(False)
    paths = {
        k: snapshot_download(r, revision=v, local_files_only=True)
        for k, (r, v) in repos.items()
    }
    tokens = {
        k: AutoTokenizer.from_pretrained(p, padding_side="left")
        for k, p in paths.items()
    }
    for tok in tokens.values():
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
    toks = list(tokens.values())

    def common(w):
        return all(
            len(tok.encode(" " + w, add_special_tokens=False)) == 1 for tok in toks
        )

    def pool(s, n):
        a = [w for w in dict.fromkeys(s.split()) if common(w)]
        assert len(a) >= n, (n, a)
        return a[:n]

    pools = [
        pool(x, 25)
        for x in [
            "red blue green black white yellow purple pink orange brown gray silver gold violet grey dark light olive bronze cream copper navy rose coral tan amber teal lavender turquoise peach charcoal ruby lime ivory crimson pearl emerald cherry midnight ocean sky chocolate",
            "dog cat horse bird bear fish lion tiger mouse rabbit cow snake elephant fox chicken duck pig sheep monkey wolf frog rat deer whale shark goat bat turtle bee spider fly eagle panda dolphin butterfly dragon camel cow horse bull",
            "teacher doctor lawyer artist actor writer engineer farmer nurse driver scientist singer chef pilot journalist soldier professor architect painter musician banker judge author manager director editor designer photographer police coach officer builder dentist hunter",
            "London Paris Tokyo Berlin Rome Moscow Madrid Chicago Boston Sydney Toronto Beijing Seattle Washington Liverpool Manchester Dublin Miami Houston Shanghai Austin Dallas Atlanta Denver Detroit Phoenix Baltimore Vancouver Montreal Oxford Cambridge Melbourne Glasgow Milan Barcelona Amsterdam Beijing Seoul Vienna Cairo Dubai Jerusalem Lisbon Brussels Athens Prague",
        ]
    ]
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
    answers = list(dict.fromkeys(w for p in pools for w in p))

    def vocab(tok):
        return {z[1:] for z in tok.get_vocab() if re.fullmatch("Ġ[A-Z][a-z]{3,10}", z)}

    names = sorted(set.intersection(*map(vocab, toks)) - set(answers))
    random.Random(18392).shuffle(names)
    keys = names[:250]
    assert len(keys) == 250

    def lowerwords(tok):
        return {z[1:] for z in tok.get_vocab() if re.fullmatch("Ġ[a-z]{4,10}", z)}

    anchors = sorted(
        set.intersection(*map(lowerwords, toks))
        - set(w.lower() for w in keys + answers)
        - set(re.findall("[a-z]+", " ".join(forms + alt).lower()))
    )
    random.Random(32921).shuffle(anchors)
    anc = anchors[:4000]
    assert len(anc) == 4000
    # Pair all matching token endpoints on the template, and unseen general prose.
    blocked = set(w.lower() for w in keys + answers)
    prose = [
        s for s in prose if not blocked.intersection(re.findall("[a-z]+", s.lower()))
    ][:768]
    # Remove calibration prefixes containing any full target token.
    for tok in toks:
        banned = {
            w[0]
            for w in tok(
                [" " + a for a in keys + answers], add_special_tokens=False
            ).input_ids
        }
        prose = [
            s
            for s, ii in zip(prose, tok(prose, add_special_tokens=False).input_ids)
            if banned.isdisjoint(ii)
        ]

    def load(tag):
        model = (
            AutoModelForCausalLM.from_pretrained(paths[tag], dtype=t.bfloat16)
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        net = model.base_model
        norm = "final_layer_norm" if tag.startswith("p") else "norm"
        layers = net.layers
        cut = len(layers) // 2
        net.layers = layers[:cut]
        final = getattr(net, norm)
        setattr(net, norm, t.nn.Identity())
        return net, layers, final, norm, model.get_output_embeddings()

    D, L, norm, attr, head = load(direction)
    dt = tokens[direction]
    cuts = {direction: len(L) // 2}
    models = [D]
    toks = [dt]

    def bridge(x, y, lam=1e-4):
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
        g.diagonal().add_(g.diagonal().mean() * lam)
        w = t.linalg.solve(g, xy)
        return w, b - a @ w

    grid = direction in ["sm", "q15"]
    levels = [0, 1, 2, 3] if grid else [2]
    dev = names[250:500]
    assert len(dev) == 250

    def collect(net, tok, layers, levels):
        net.layers = layers[: len(layers) * max(levels) // 4]
        arrays = {i: [] for i in levels}
        endpoints = []

        def batch(strings, template=True):
            enc = tok(
                strings,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=True,
                max_length=64,
            )
            offs = enc.pop("offset_mapping").tolist()
            enc = enc.to("cuda")
            pos = (enc.attention_mask.cumsum(1) - 1).clamp_min(0)
            h = net(
                **enc, position_ids=pos, use_cache=False, output_hidden_states=True
            ).hidden_states
            hs = {i: h[len(layers) * i // 4] for i in levels}
            if template:
                assert enc.attention_mask.min() == 1
                assert all(
                    row[1][1] == len(s.split()[1]) + 6 for row, s in zip(offs, strings)
                )
            return hs, offs

        nt = 0
        for j, f in enumerate(forms):
            for k in range(1000 * j, 1000 * (j + 1), 125):
                hs, offs = batch([f.format(w) for w in anc[k : k + 125]])
                idx = [
                    (a, b)
                    for a, row in enumerate(offs)
                    for b, (_, v) in enumerate(row)
                    if v
                ]
                for i in levels:
                    arrays[i].append(hs[i].flatten(0, 1))
                endpoints.extend((a + k, offs[a][b][1]) for a, b in idx)
        nt = len(endpoints)
        for k in range(0, len(prose), 64):
            hs, offs = batch(prose[k : k + 64], False)
            idx = [
                (a, b)
                for a, row in enumerate(offs)
                for b, (_, v) in enumerate(row)
                if v
            ]
            for i in levels:
                arrays[i].append(hs[i][tuple(map(list, zip(*idx)))])
            endpoints.extend((4000 + a + k, offs[a][b][1]) for a, b in idx)
        tests = {i: [] for i in levels}
        for f in forms:
            chunks = [
                batch([f.format(w) for w in (keys + dev)[k : k + 125]])[0]
                for k in range(0, 500, 125)
            ]
            for i in levels:
                tests[i].append(t.cat([z[i] for z in chunks]))
        return {i: t.cat(arrays[i]) for i in levels}, tests, endpoints, nt

    Y, N, ye, nt = collect(D, dt, L, levels)
    out = dict(
        dst=direction,
        keys=keys,
        dev=dev,
        forms=forms,
        pairs={},
        scores={},
        decode={},
        repos=repos,
    )

    def cos(a, b):
        return F.cosine_similarity(a.float(), b.float(), dim=-1).mean().item()

    # Decode unseen identifiers against 250 candidate embeddings.
    def emb(words):
        ids = dt(
            [" " + w for w in words], add_special_tokens=False, return_tensors="pt"
        ).input_ids.cuda()
        return D.get_input_embeddings()(ids[:, 0]).float()

    target = emb(anc)
    db = F.normalize(emb(dev) - target.mean(0))
    for i in levels:
        for loc, p in [("name", 1), ("last", -1)]:
            start = 0
            rows = []
            for f, z in zip(forms, N[i]):
                npos = z.size(1)
                rows.append(
                    Y[i][start : start + 1000 * npos].view(1000, npos, -1)[:, p]
                )
                start += 1000 * npos
            w, b = bridge(t.cat(rows), target)
            zz = t.cat([z[250:, p] for z in N[i]]).float()
            pred = F.normalize(zz @ w + b - target.mean(0)) @ db.T
            out["decode"][str(i) + loc] = (
                (pred.argmax(1) == t.arange(250, device="cuda").repeat(4))
                .float()
                .mean()
                .item()
            )
    panels = {}

    def calibrate(tag):
        R, M, *_ = load(tag)
        lv = levels if tag in ["sm", "q15"] else [2]
        X, S, xe, _ = collect(R, tokens[tag], M, lv)
        look = {e: j for j, e in enumerate(xe)}
        idx = [(j, look[e]) for j, e in enumerate(ye) if e in look]
        yi, xi = map(list, zip(*idx))
        for a in lv:
            x = X[a][xi]
            for b in lv:
                y = Y[b][yi]
                cfg = {"standard": (x, y, 1e-4)}
                if a == b == 2:
                    subset = [
                        j for j, h in enumerate(yi) if h >= nt or ye[h][0] % 4 == 0
                    ]
                    cfg.update(
                        strong=(x, y, 0.01),
                        weak=(x, y, 1e-6),
                        small=(x[subset], y[subset], 1e-4),
                    )
                for mode, (xx, yy, lam) in cfg.items():
                    w, c = bridge(xx, yy, lam)
                    zs = [(v.float() @ w + c).bfloat16() for v in S[a]]
                    key = f"{tag}_{a}_{b}_{mode}"
                    panels[key] = (b, [v[:250].clone() for v in zs])
                    metrics = {}
                    for loc, p in [("name", 1), ("last", -1)]:
                        u = t.cat([v[250:, p].float() for v in zs])
                        v = t.cat([v[250:, p].float() for v in N[b]])
                        metrics[loc + "_raw"] = cos(u, v)
                        u = u.view(4, 250, -1)
                        v = v.view(4, 250, -1)
                        u = u - u.mean(1, keepdim=True)
                        v = v - v.mean(1, keepdim=True)
                        metrics[loc + "_cos"] = cos(u, v)
                        metrics[loc + "_error"] = (
                            (u - v).norm() / v.norm().clamp_min(1e-6)
                        ).item()
                    out["pairs"][key] = metrics

    for tag in repos:
        if tag != direction and (not repeat or tag in ["sm", "q15"]):
            calibrate(tag)
            print(direction, "calibrated", tag, flush=True)
            gc.collect()
    Y.clear()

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
        x = models[i](**enc, position_ids=pos, use_cache=False).last_hidden_state
        return x, offs, enc.input_ids

    def panelmid(i, form, words):
        chunks = [
            lower(i, [form.format(w) for w in words[k : k + 128]])[0]
            for k in range(0, len(words), 128)
        ]
        return t.cat(chunks)

    fixed = 3 * len(L) // 4
    D.layers = L[:fixed]
    common = [panelmid(0, form, keys) for form in forms]
    setattr(D, attr, norm)
    pristine = {k: v.cpu().clone() for k, v in L.state_dict().items()}
    ids = t.tensor(
        [dt.encode(" " + a, add_special_tokens=False)[0] for a in answers],
        device="cuda",
    )
    assert len(set(ids.tolist())) == len(answers)

    def predict(z, ix=None):
        with t.autocast("cuda", dtype=t.bfloat16):
            h = D(inputs_embeds=z, use_cache=False).last_hidden_state
            return head(h[:, -1] if ix is None else h[ix]).float()

    def train(first, seed, shift):
        L.requires_grad_(False).bfloat16()
        L.load_state_dict(pristine)
        D.layers = L[first:]
        params = list(D.layers.float().parameters())
        for p in params:
            p.requires_grad_(True)
        rng = random.Random(seed)
        perm = []
        for j, pool_j in enumerate(pools):
            while True:
                row = pool_j * (250 // len(pool_j))
                rng.shuffle(row)
                clashes = [
                    i for i in range(250) if any(row[i] == before[i] for before in perm)
                ]
                for i in clashes:
                    candidates = [
                        u
                        for u in range(250)
                        if all(
                            row[u] != before[i] and row[i] != before[u]
                            for before in perm
                        )
                    ]
                    u = rng.choice(candidates)
                    row[i], row[u] = row[u], row[i]
                if all(len(set(v)) == j + 1 for v in zip(*perm, row)):
                    break
            perm.append(row)
        if shift:
            if kind == "geo":
                perm = perm[1:] + perm[:1]
            else:
                perm = [
                    [pool_j[(pool_j.index(w) + 11) % 25] for w in row]
                    for pool_j, row in zip(pools, perm)
                ]
        labels = ids[
            t.tensor([answers.index(w) for row in perm for w in row], device="cuda")
        ]
        trainx = common
        opt = t.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
        gen = t.Generator(device="cuda").manual_seed(seed + 100)
        for step in range(steps):
            if step % 8 == 0:
                order = t.randperm(n, device="cuda", generator=gen).chunk(8)
            ix = order[step % 8]
            with t.enable_grad():
                opt.zero_grad(set_to_none=True)
                loss = 0
                for j in range(4):
                    ii = ix[(ix // 250) == j]
                    if len(ii):
                        loss = loss + F.cross_entropy(
                            predict(trainx[j][ii % 250]), labels[ii], reduction="sum"
                        ) / len(ix)
                loss.backward()
                t.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
        opt.zero_grad(set_to_none=True)
        del opt
        out["gold"] = labels.tolist()

        def score(k, b, zs):
            D.layers = L[len(L) * b // 4 :]
            pred = t.cat([predict(u).argmax(1) for z in zs for u in z.split(125)])
            out["scores"][k] = pred.tolist()

        noise = t.Generator(device="cuda").manual_seed(991)

        def randomize(x, scale):
            z = t.randn(x.shape, generator=noise, device="cuda")
            return (
                x.float()
                + scale * F.normalize(z) * x.float().norm(dim=-1, keepdim=True)
            ).bfloat16()

        for b in levels:
            native = [v[:250] for v in N[b]]
            score(f"native_{b}", b, native)
            for pos in ["name", "suffix"]:
                swaps = []
                for v in native:
                    u = v.clone()
                    sl = slice(1, 2) if pos == "name" else slice(2, None)
                    u[:, sl] = v[:, sl].roll(1, 0)
                    swaps.append(u)
                score(f"swap_{b}_{pos}", b, swaps)
            if b == 2:
                for scale in (
                    [0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
                    if repeat
                    else [0.1, 0.25, 0.5, 1.0, 2.0]
                ):
                    score(f"noise_{scale}", b, [randomize(v, scale) for v in native])
        for k, (b, zs) in panels.items():
            score(k, b, zs)
            if k.endswith("_2_2_standard"):
                for pos in ["name", "suffix"]:
                    vs = []
                    for z in zs:
                        v = z.clone()
                        sl = slice(1, 2) if pos == "name" else slice(2, None)
                        v[:, sl] = z[:, sl].float().mean(0).bfloat16()
                        vs.append(v)
                    score(k + "_erase_" + pos, b, vs)
                if repeat:
                    for part in ("name", "suffix", "prefix", "except_name"):
                        vs = []
                        for z, v in zip(zs, N[2]):
                            assert z.shape[1] == v.shape[1]
                            u = z.clone()
                            if part == "name":
                                u[:, 1] = v[:250, 1]
                            if part == "prefix":
                                u[:, 0] = v[:250, 0]
                            if part == "suffix":
                                u[:, 2:] = v[:250, 2:]
                            if part == "except_name":
                                u = v[:250].clone()
                                u[:, 1] = z[:, 1]
                            vs.append(u)
                        score(k + "_restore_" + part, b, vs)
        print(
            direction,
            "native",
            sum(x == y for x, y in zip(out["gold"], out["scores"]["native_2"])),
            flush=True,
        )

    if repeat:
        out["replicas"] = []
        for seed in [917248, 917249, 917250]:
            out["scores"] = {}
            train(fixed, seed, 0)
            out["replicas"].append(
                dict(seed=seed, scores=out["scores"], gold=out["gold"])
            )
    else:
        train(fixed, 917247, 0)
    return out


@app.local_entrypoint()
def main(only: str = "", repeat: bool = False):
    suffix = ".repeat.json" if repeat else ".json"
    if repeat:
        only = "sm,q15"
    repos = json.loads(Path("../models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../../../blind/passages.json").read_text())]
    jobs = [
        (k, repos, prose, repeat)
        for k in (
            only.split(",")
            if only
            else ["sm", "q15", "p16", "p41", "q05", "q3b", "q30", "base"]
        )
        if not Path(k + suffix).exists()
    ]
    for r in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERROR", repr(r), flush=True)
            continue
        Path(r["dst"] + suffix).write_text(json.dumps(r))
        print("saved", r["dst"], flush=True)

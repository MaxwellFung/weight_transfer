import modal, json
from pathlib import Path

app = modal.App("fact-relations-sweep")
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
catalog = dict(
    q05="Qwen/Qwen2.5-0.5B-Instruct",
    q15="Qwen/Qwen2.5-1.5B-Instruct",
    q30="Qwen/Qwen2.5-3B-Instruct",
    q3b="Qwen/Qwen3-1.7B-Base",
    sm="HuggingFaceTB/SmolLM2-1.7B-Instruct",
    eu="utter-project/EuroLLM-1.7B",
    p16="EleutherAI/pythia-160m",
    p41="EleutherAI/pythia-410m",
    base="Qwen/Qwen2.5-1.5B",
)


@app.function(image=img, volumes={root: vol}, timeout=300)
def check():
    import glob, os, re
    from transformers import AutoTokenizer, AutoConfig

    names = anc = None
    ts = []
    chosen = {}
    for tag, repo in catalog.items():
        for path in glob.glob(
            root
            + "/huggingface/hub/models--"
            + repo.replace("/", "--")
            + "/snapshots/*"
        ):
            try:
                c = AutoConfig.from_pretrained(path)
                tok = AutoTokenizer.from_pretrained(path)
                print(
                    tag, c.model_type, c.num_hidden_layers, os.listdir(path), flush=True
                )
                if not glob.glob(path + "/*.safetensors") and not glob.glob(
                    path + "/*.bin"
                ):
                    continue
                v = {s[1:] for s in tok.get_vocab() if s.startswith(("Ġ", "▁"))}
                n = {s for s in v if re.fullmatch("[A-Z][a-z]{3,10}", s)}
                a = {s for s in v if re.fullmatch("[a-z]{4,10}", s)}
                if names is not None:
                    n &= names
                    a &= anc
                print(
                    tag, len(n), len(a), tok.encode(" London", add_special_tokens=False)
                )
                if len(n) < 400 or len(a) < 4200:
                    continue
                names, anc = n, a
                ts.append(tok)
                chosen[tag] = (repo, path.split("/")[-1])
                break
            except Exception as e:
                print(tag, str(e)[:300])
    return chosen


@app.local_entrypoint()
def inspect_cache():
    Path("models.json").write_text(json.dumps(check.remote()))


@app.function(
    image=img,
    volumes={root: vol},
    gpu="H100",
    memory=49152,
    cpu=4,
    timeout=1200,
    max_containers=6,
)
def run(direction, repos, prose, n=1000, lr=3e-5, steps=160):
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

    def panelmid(i, form, words):
        chunks = [
            lower(i, [form.format(w) for w in words[k : k + 128]])[0]
            for k in range(0, len(words), 128)
        ]
        return t.cat(chunks)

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

    def digest(x):
        return hashlib.sha256(
            x.contiguous().view(t.uint8).cpu().numpy().tobytes()
        ).hexdigest()

    panels = {
        j: {"native": [panelmid(0, f, keys) for f in fs]}
        for j, fs in enumerate([forms, alt])
    }
    hashes = {}
    counts = {}

    def calibrate(tag):
        R = load(tag)[0]
        cuts[tag] = len(R.layers)
        models.append(R)
        toks.append(tokens[tag])
        for tok in toks:
            for form in forms + alt:
                assert (
                    len(
                        set(
                            map(
                                len,
                                tok(
                                    [form.format(w) for w in keys],
                                    add_special_tokens=False,
                                ).input_ids,
                            )
                        )
                    )
                    == 1
                )
        xs = []
        ys = []
        sh = []
        gx = []
        gy = []
        for j, form in enumerate(forms):
            group = anc[j * 1000 : (j + 1) * 1000]
            for k in range(0, 1000, 125):
                words = group[k : k + 125]
                d, r, _, ii, jj = align([form.format(w) for w in words])
                xs.append(r[jj])
                ys.append(d[ii])
                sh.append(d.roll(1, 0)[ii])
        nt = sum(len(v) for v in xs)
        for k in range(0, len(prose), 64):
            d, r, _, ii, jj = align(prose[k : k + 64])
            xs.append(r[jj])
            ys.append(d[ii])
            sh.append(d[ii])
        x = t.cat(xs)
        y = t.cat(ys)
        maps = {
            "matched": bridge(x, y),
            "wrong": bridge(x, t.cat(sh)),
            "prose": bridge(x[nt:], y[nt:]),
        }
        counts[tag] = [nt, len(x) - nt]
        for k, (w, b) in maps.items():
            key = tag + "_" + k
            hashes[key] = [digest(w), digest(b)]
            for j, fs in enumerate([forms, alt]):
                panels[j][key] = [
                    (panelmid(1, f, keys).float() @ w + b).bfloat16() for f in fs
                ]
        models.pop()
        toks.pop()
        print(direction, tag, counts[tag], flush=True)

    for tag in repos:
        if tag != direction:
            calibrate(tag)
            gc.collect()
    print(direction, "all frozen", flush=True)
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
    out = dict(
        direction=direction,
        depth=depth,
        cuts=cuts,
        repos=repos,
        n=n,
        lr=lr,
        steps=steps,
        keys=keys,
        answers=answers,
        answer_ids=ids.tolist(),
        forms=forms,
        alt=alt,
        pools=pools,
        kind=kind,
        fixed_input=[digest(z) for z in common],
        maps=hashes,
        calib=counts,
        runs=[],
    )

    def predict(z, ix=None):
        with t.autocast("cuda", dtype=t.bfloat16):
            h = D(inputs_embeds=z, use_cache=False).last_hidden_state
            return head(h[:, -1] if ix is None else h[ix]).float()

    def measure():
        D.layers = L[cuts[direction] :]
        return {
            k: {
                str(j): t.cat(
                    [predict(z).argmax(1) for zz in panels[j][k] for z in zz.split(125)]
                ).tolist()
                for j in [0, 1]
            }
            for k in panels[0]
        }

    out["pre"] = measure()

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
        check = hashlib.sha256()
        for p in params:
            check.update(p.detach().contiguous().view(t.uint8).cpu().numpy().tobytes())
        rec = measure()
        print(
            direction,
            depth,
            first,
            seed,
            shift,
            {
                k: sum(i == j for i, j in zip(v["0"], labels.tolist()))
                for k, v in rec.items()
            },
            flush=True,
        )
        return dict(
            first=first,
            seed=seed,
            shift=shift,
            gold=labels.tolist(),
            params=sum(p.numel() for p in params),
            weights=check.hexdigest(),
            post=rec,
        )

    for first in [fixed]:
        for seed in [694113, 824091]:
            for shift in [0, 1]:
                out["runs"].append(train(first, seed, shift))
    out["time"] = time.monotonic() - start
    return out


@app.local_entrypoint()
def main(only: str = ""):
    repos = json.loads(Path("models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../../blind/passages.json").read_text())]
    jobs = [
        (k, repos, prose)
        for k in (only.split(",") if only else repos)
        if not Path(k + ".json").exists()
    ]
    for r in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERROR", repr(r), flush=True)
            continue
        Path(r["direction"] + ".json").write_text(json.dumps(r))
        print("saved", r["direction"], r["time"], flush=True)

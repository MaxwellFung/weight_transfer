import modal, json
from pathlib import Path

app = modal.App("fact-depth-v1")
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
    timeout=750,
    max_containers=6,
)
def run(direction, depth, prose, docs, n=1000, lr=3e-5, steps=160):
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
    panel = t.load(
        root + "/transfer_audit_a/0.pt", map_location="cpu", weights_only=True
    )
    answers = panel["test"][1000:1100]
    forms = panel["forms"][:]
    forms[0] = "The password for {} is"

    def vocab(tok):
        return {z[1:] for z in tok.get_vocab() if re.fullmatch("Ġ[a-z]{4,10}", z)}

    candidates = sorted(
        (vocab(toks[0]) & vocab(toks[1]))
        - set(panel["test"])
        - set(re.findall("[a-z]+", " ".join(forms).lower()))
    )
    random.Random(923560).shuffle(candidates)
    keys = candidates[:1000]
    anc = candidates[1000:5000]
    assert len(set(keys + answers + anc)) == 5100
    del panel
    D, R = models
    dt, rt = toks
    for tok in toks:
        assert all(
            len(seq) == 1
            for seq in tok(
                [" " + a for a in keys + anc + answers], add_special_tokens=False
            ).input_ids
        )
        assert all(
            len(seq) == 5
            for seq in tok(
                [forms[0].format(a) for a in keys + anc], add_special_tokens=False
            ).input_ids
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

    def panelmid(i, form, words):
        chunks = [
            lower(i, [form.format(w) for w in words[k : k + 128]])[0]
            for k in range(0, len(words), 128)
        ]
        return t.cat(chunks)

    # Pair all matching token endpoints on the template, and unseen general prose.
    blocked = set(keys + answers)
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
    xs = []
    ys = []
    sh = []
    for k in range(0, len(anc), 128):
        d, r, _, ii, jj = align([forms[0].format(w) for w in anc[k : k + 128]])
        xs.append(r[jj])
        ys.append(d[ii])
        sh.append(d.roll(1, 0)[ii])
    nt = sum(len(x) for x in xs)
    for k in range(0, len(prose), 64):
        d, r, _, ii, jj = align(prose[k : k + 64])
        xs.append(r[jj])
        ys.append(d[ii])
        sh.append(ys[-1][t.randperm(len(ii[0]))])
    print("tokens", [tok.tokenize(forms[0].format(anc[0])) for tok in toks], flush=True)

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
        "wrong": bridge(x, t.cat(sh[:32] + ys[32:])),
        "prose": bridge(x[nt:], y[nt:]),
    }
    gx = []
    gy = []
    for k in range(0, len(anc), 128):
        d, r, _, ii, jj = align(
            ["The story about {} was".format(w) for w in anc[k : k + 128]]
        )
        gx.append(r[jj])
        gy.append(d[ii])
    maps["story"] = bridge(t.cat(gx + [x[nt:]]), t.cat(gy + [y[nt:]]))
    print("bridges frozen", direction, depth, len(prose), nt, flush=True)

    def apply(name, z):
        w, b = maps[name]
        return (z.float() @ w + b).bfloat16()

    # Generate the fact labels only after all maps are fixed.
    ids = t.tensor(
        [dt.encode(" " + a, add_special_tokens=False)[0] for a in answers],
        device="cuda",
    )
    assert len(set(ids.tolist())) == 100

    panels = {}
    for j in [0, 3]:
        d, r = [panelmid(i, forms[j], keys) for i in range(2)]
        panels[j] = {"native": d, **{k: apply(k, r) for k in maps}}
    d, r, proseids, ii, jj = align(docs)
    keep = [
        q
        for q, (i, j) in enumerate(zip(*ii))
        if j < d.size(1) - 1
        and j >= 3
        and d.size(1) - 1 - j < 60
        and jj[1][q] < r.size(1) - 1
    ]

    def subset(ix):
        return tuple([z[q] for q in keep] for z in ix)

    di, ri = subset(ii), subset(jj)
    target = proseids[di[0], [q + 1 for q in di[1]]]
    assert all(
        len(dt.encode(s, add_special_tokens=False)) >= 64
        and len(rt.encode(s, add_special_tokens=False)) >= 64
        for s in docs
    )
    # Save pristine block weights and compute the fixed training input in a single native pass.
    fixed = 3 * ns[0] // 4
    D.model.layers = layers[0][:fixed]
    common = panelmid(0, forms[0], keys)
    D.model.norm = norms[0]
    native = panels[0]["native"]
    pristine = {k: v.cpu().clone() for k, v in layers[0].state_dict().items()}

    def digest(x):
        return hashlib.sha256(
            x.contiguous().view(t.uint8).cpu().numpy().tobytes()
        ).hexdigest()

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
        forms=[forms[0], forms[3]],
        calib=[nt, len(x) - nt],
        nprose=len(target),
        fixed_input=digest(common),
        maps={k: [digest(w), digest(b)] for k, (w, b) in maps.items()},
        runs=[],
    )

    def predict(z, ix=None):
        with t.autocast("cuda", dtype=t.bfloat16):
            h = D.model(inputs_embeds=z, use_cache=False).last_hidden_state
            return D.lm_head(h[:, -1] if ix is None else h[ix]).float()

    def measure():
        result = {}
        D.model.layers = layers[0][cuts[0] :]
        for k in panels[0]:
            row = {}
            for j in [0, 3]:
                row[str(j)] = t.cat(
                    [predict(z).argmax(1) for z in panels[j][k].split(125)]
                ).tolist()
            z = predict(d, di) if k == "native" else predict(apply(k, r), ri)
            row["nll"] = F.cross_entropy(z, target).item()
            row["acc"] = (z.argmax(1) == target).float().mean().item()
            del z
            result[k] = row
        return result

    out["pre"] = measure()

    def train(first, seed, shift):
        layers[0].requires_grad_(False).bfloat16()
        layers[0].load_state_dict(pristine)
        D.model.layers = layers[0][first:]
        params = list(D.model.layers.float().parameters())
        for p in params:
            p.requires_grad_(True)
        perm = list(range(100)) * 10
        random.Random(seed).shuffle(perm)
        yi = (t.tensor(perm, device="cuda") + shift) % 100
        labels = ids[yi]
        trainx = common if first == fixed else native
        opt = t.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
        gen = t.Generator(device="cuda").manual_seed(seed + 100)
        for step in range(steps):
            if step % 8 == 0:
                order = t.randperm(n, device="cuda", generator=gen).chunk(8)
            ix = order[step % 8]
            with t.enable_grad():
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(predict(trainx[ix]), labels[ix])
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

    for first in [fixed, cuts[0]] if depth < 3 else [cuts[0]]:
        for seed in [694113, 824091]:
            for shift in [0, 41]:
                out["runs"].append(train(first, seed, shift))
    out["time"] = time.monotonic() - start
    return out


@app.local_entrypoint()
def main(depths: str = "32104", directions: str = "1,-1"):
    docs = json.loads(Path("../blind/review/eval_text.json").read_text())
    prose = [s for s, _ in json.loads(Path("../blind/passages.json").read_text())]
    for r in run.starmap(
        [(int(d), int(a), prose, docs) for a in depths for d in directions.split(",")],
        order_outputs=False,
    ):
        Path(f"result_{r['direction']}_{r['depth']}.json").write_text(json.dumps(r))
        print("finished", r["direction"], r["depth"], r["time"])

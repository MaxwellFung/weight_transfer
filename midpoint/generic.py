import modal, json
from pathlib import Path

app = modal.App("midpoint-donation")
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
    image=img, volumes={root: vol}, gpu="H100", memory=32768, cpu=5, timeout=600
)
def run(direction, shift, prose, docs, n, lr, steps, short):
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

    import contextlib

    t = torch
    t.set_grad_enabled(False)
    panel = t.load(
        root + "/transfer_audit_a/0.pt", map_location="cpu", weights_only=True
    )
    keys = panel["test"][:n]
    answers = panel["test"][1000:1100]
    anc = panel["anc"][:4000]
    forms = panel["forms"][:]
    forms[0] = "The password for {} is" if short else forms[0]
    assert len(set(keys + answers + anc)) == n + 4100
    del panel
    D, R = models
    dt, rt = toks
    print("loaded", direction, shift, forms[0], flush=True)
    halves = []
    for m in models:
        cut = len(m.model.layers) // 2
        halves.append((m.model.layers[cut:], m.model.norm))
        m.model.layers = m.model.layers[:cut]
        m.model.norm = t.nn.Identity()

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

    def grouped(words):
        return [panelmid(i, forms[0], words) for i in range(2)]

    # Pair all matching token endpoints on the template, and unseen general prose.
    blocked = set(keys + answers)
    prose = [
        s for s in prose if not blocked.intersection(re.findall("[a-z]+", s.lower()))
    ][:768]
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

    def bridge(x, y, kind):
        x = x.float()
        y = y.float()
        weight = (
            1 / (y.norm(dim=1, keepdim=True) + 1e-6)
            if kind == "weighted"
            else t.ones_like(x[:, :1])
        )
        mass = weight.square() / weight.square().sum()
        a = (mass * x).sum(0)
        b = (mass * y).sum(0)
        x = (x - a) * weight
        y = (y - b) * weight
        xy = x.T @ y
        if kind == "orth":
            u, _, v = t.linalg.svd(xy, full_matrices=False, driver="gesvd")
            w = u @ v
            w = w * (y.norm() / (x @ w).norm())
        else:
            g = x.T @ x
            g.diagonal().add_(
                g.diagonal().mean() * (0.01 if kind == "ridge" else 0.0001)
            )
            w = t.linalg.solve(g, xy)
        return w, b - a @ w

    x = t.cat(xs)
    y = t.cat(ys)
    maps = {k: bridge(x, y, k) for k in ["weighted"]}
    for tag, form in [
        ("story", "The story about {} was"),
        ("price", "The price of {} is"),
        ("word", "We saw {} today."),
    ]:
        xx = []
        yy = []
        for k in range(0, len(anc), 128):
            d, r, _, ii, jj = align([form.format(w) for w in anc[k : k + 128]])
            xx.append(r[jj])
            yy.append(d[ii])
        maps[tag] = bridge(t.cat(xx + [x[nt:]]), t.cat(yy + [y[nt:]]), "weighted")
    maps["neutral"] = bridge(x[nt:], y[nt:], "weighted")
    print("bridges frozen", direction, shift, x.shape, nt, flush=True)

    def apply(name, z):
        w, b = maps[name]
        return (z.float() @ w + b).bfloat16()

    # Generate the fact labels only after all maps are fixed.
    perm = list(range(100)) * (n // 100)
    random.Random(733802).shuffle(perm)
    yi = (t.tensor(perm, device="cuda") + shift) % 100
    ids = t.tensor(
        [dt.encode(" " + a, add_special_tokens=False)[0] for a in answers],
        device="cuda",
    )
    assert len(set(ids.tolist())) == 100
    labels = ids[yi]
    panels = {}
    for j in [0, 3]:
        d, r = [panelmid(i, forms[j], keys) for i in range(2)]
        panels[j] = {"donor": d, **{k: apply(k, r) for k in maps}}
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
    D.model.layers, D.model.norm = halves[0]
    params = list(D.model.layers.float().parameters())
    for p in params:
        p.requires_grad_(True)

    def predict(z, ix=None):
        with t.autocast("cuda", dtype=t.bfloat16):
            h = D.model(inputs_embeds=z, use_cache=False).last_hidden_state
            return D.lm_head(h[:, -1] if ix is None else h[ix]).float()

    out = dict(
        short=short,
        direction=direction,
        shift=shift,
        repos=repos,
        n=n,
        lr=lr,
        steps=steps,
        labels=yi.tolist(),
        keys=keys,
        answers=answers,
        forms=[forms[0], forms[3]],
        calib=[nt, len(x) - nt],
        nprose=len(target),
        trainable=sum(p.numel() for p in params),
        records={},
    )

    def report(step, full=True):
        rec = {}
        for k in panels[0]:
            row = {}
            for j in [0, 3] if full else [0]:
                v = t.cat(
                    [predict(q).topk(1).indices[:, 0] for q in panels[j][k].split(128)]
                )
                row[str(j)] = int((v == labels).sum())
                row["pred" + str(j)] = v.tolist()
            if full:
                z = predict(d, di) if k == "donor" else predict(apply(k, r), ri)
                row["nll"] = F.cross_entropy(z, target).item()
                row["prose_acc"] = (z.argmax(1) == target).float().mean().item()
                del z
            rec[k] = row
        out["records"][step] = rec
        print(
            direction,
            shift,
            step,
            {
                k: (v["0"], v.get("3"), round(v.get("nll", 0), 2))
                for k, v in rec.items()
            },
            flush=True,
        )

    report(0)
    opt = t.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
    for step in range(1, steps + 1):
        if (step - 1) % 8 == 0:
            order = t.randperm(n, device="cuda").chunk(8)
        ix = order[(step - 1) % 8]
        with t.enable_grad():
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(predict(panels[0]["donor"][ix]), labels[ix])
            loss.backward()
            t.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        if step in [16, 32, 64, 128, steps]:
            report(step, step in [64, steps])
    out["time"] = time.monotonic() - start
    return out


@app.local_entrypoint()
def main(n: int = 1000, lr: float = 0.00003, steps: int = 160, shifts: str = "0,41"):
    docs = json.loads(Path("../blind/review/eval_text.json").read_text())
    prose = [s for s, _ in json.loads(Path("../blind/passages.json").read_text())]
    for r in run.starmap(
        [
            (d, int(s), prose, docs, n, lr, steps, short)
            for short in [1]
            for s in shifts.split(",")
            for d in [1, -1]
        ],
        order_outputs=False,
    ):
        Path(
            f"generic{r['short']}_{r['direction']}_{r['shift']}_{n}_{lr}_{steps}.json"
        ).write_text(json.dumps(r))

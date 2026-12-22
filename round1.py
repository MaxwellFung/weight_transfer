"""Two-way matrix transplant. All linear maps fitted before random facts exist."""

import modal, json
from pathlib import Path

app = modal.App("whole-module-pilot")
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
    image=img, volumes={root: vol}, gpu="H100", memory=32768, cpu=5, timeout=1200
)
def run(direction, mode, dm, rm):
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

    def vocab(t):
        return {
            s[1:]: v
            for v in range(len(t))
            if re.fullmatch(" [a-z]{4,10}", s := t.decode([v]))
        }

    import hashlib

    torch.set_grad_enabled(False)
    vv = list(map(vocab, toks))
    colors = "red green blue yellow orange black white brown purple pink".split()
    common = sorted((vv[0].keys() & vv[1].keys()) - set(colors))
    random.Random(28183).shuffle(common)
    keys = common[:1000]
    anchors = common[1000:4072]
    assert len(anchors) == 3072, len(common)
    D, R = models
    a, b = [m.config.hidden_size for m in models]
    X, Y = [
        m.model.embed_tokens.weight[[v[w] for w in anchors]].float()
        for m, v in zip(models, vv)
    ]

    def fit(x, y, kind="rot"):
        x = x - x.mean(0)
        y = y - y.mean(0)
        if kind == "ridge":
            g = x.T @ x
            g.diagonal().add_(0.1 * g.diagonal().mean())
            return torch.linalg.solve(g, x.T @ y)
        u, _, vt = torch.linalg.svd(x.T @ y, full_matrices=False)
        return u @ vt

    P = fit(X, Y)
    maps = {"embed": (P.T, P), "wrong": (P.T[:, torch.randperm(a, device="cuda")], P)}
    Q = fit(X, Y[torch.randperm(len(Y), device="cuda")])
    maps["shuffle"] = (Q.T, Q)
    I = torch.eye(max(a, b), device="cuda")[:a, :b]
    maps["direct"] = (I.T, I)
    rep = dict(
        repos=repos,
        mode=mode,
        keys=keys,
        anchors=anchors,
        colors=colors,
        dims=[a, b],
        digest=hashlib.sha256(P.cpu().numpy().tobytes()).hexdigest(),
    )

    def batch(i, ss):
        data = toks[i](
            ss, padding=True, return_tensors="pt", add_special_tokens=False
        ).to("cuda")
        mask = data.attention_mask
        return dict(
            **data, position_ids=(mask.cumsum(1) - 1).clamp_min(0), use_cache=False
        )

    def last(i, ss):
        L = models[i].model.layers[-1]
        c = []

        def hook(mod, arg, out):
            c.append((arg[0][:, -1].float(), out[:, -1].float()))

        h = L.mlp.register_forward_hook(hook)
        h2 = L.mlp.down_proj.register_forward_hook(hook)
        try:
            models[i].model(**batch(i, ss))
        finally:
            h.remove()
            h2.remove()
        return c[1][0], c[0][0], c[1][1]

    def get(i, ss):
        return [
            torch.cat(t)
            for t in zip(*(last(i, ss[j : j + 128]) for j in range(0, len(ss), 128)))
        ]

    def fold(layer, io):
        mi, mo = io
        return (
            mi @ layer.gate_proj.weight.float().T,
            mi @ layer.up_proj.weight.float().T,
            layer.down_proj.weight.float().T @ mo,
        )

    def apply(x, f):
        g, u, d = f
        return (F.silu(x @ g) * (x @ u)) @ d

    if mode in ("facts", "check"):
        cal = [f"An article about {k}" for k in anchors[:1024]]
        (dx, _, dy), (rx, _, ry) = [get(i, cal) for i in range(2)]
        for k in ["rot", "ridge"]:
            maps[k] = (fit(rx, dx, k), fit(dy, ry, k))
        layer = D.model.layers[-1].mlp
        if mode == "check":
            maps["inputscale"] = (
                P.T * (dx.square().mean() / (rx @ P.T).square().mean()).sqrt(),
                P,
            )
            ctx = [f"Codebook entry. Key: {w}\nColor:" for w in anchors[:1024]]
            (cx, _, cy), (sx, _, sy) = [get(i, ctx) for i in range(2)]
            maps["context"] = (fit(sx, cx, "ridge"), fit(cy, sy, "ridge"))
            maps["context_embed"] = (fit(sx, cx, "ridge"), P)
        frozen = {k: fold(layer, v) for k, v in maps.items() if k != "wrong"}

        def rms(z):
            return z.square().mean().sqrt()

        scales = {k: float(rms(ry) / rms(apply(rx, v))) for k, v in frozen.items()}
        rep["scales"] = scales
        forms = ["Codebook entry. Key: {}\nColor:", "Key: {}\nAssigned color:"]
        ss = [[s.format(w) for w in keys] for s in forms]
        _, z, baseD = get(0, ss[0])

        # Last-token logit effects are exact in real arithmetic for the last MLP.
        def base(i, txt):
            x, _, y = get(i, txt)
            residual = []

            def hook(m, args, out):
                residual.append(args[0][:, -1].float())

            h = models[i].model.norm.register_forward_hook(hook)
            for j in range(0, len(txt), 128):
                models[i].model(**batch(i, txt[j : j + 128]))
            h.remove()
            return x, torch.cat(residual) - y, y

        rd = base(0, ss[0])[1]
        panels = [
            base(1, q)
            for q in ss + [["An article about " + w for w in common[4072:4272]]]
        ]
        assert len(panels[-1][0]) == 200

        def logits(i, x):
            m = models[i]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return m.lm_head(m.model.norm(x.bfloat16())).float()

        assert all(
            len(t.encode(" " + c, add_special_tokens=False)) == 1
            for c in colors
            for t in toks
        )
        labels = [
            torch.tensor(
                [t.encode(" " + c, add_special_tokens=False)[0] for c in colors],
                device="cuda",
            )
            for t in toks
        ]
        results = []
        for n, seed in [(100, 191), (100, 192), (1000, 193)]:
            ys = list(range(10)) * (n // 10)
            random.Random(seed).shuffle(ys)
            t = labels[0][ys]
            truth = labels[1][ys]
            rec = dict(n=n, seed=seed, y=ys, tests={})
            with torch.enable_grad():
                delta = torch.zeros_like(
                    layer.down_proj.weight, dtype=torch.float32, requires_grad=True
                )
                opt = torch.optim.AdamW([delta], lr=0.0003, weight_decay=0.0)
                limit = 400 if mode == "check" and n == 1000 else 80
                for step in range(limit + 1):
                    opt.zero_grad(set_to_none=True)
                    out = logits(0, rd[:n] + baseD[:n] + F.linear(z[:n], delta))
                    hits = int((out.argmax(1) == t).sum())
                    loss = F.cross_entropy(out, t)
                    if (hits == n and loss.item() < 0.02) or step == limit:
                        break
                    loss.backward()
                    opt.step()
            rec["donor"] = [hits, step, float(loss.detach())]

            def test(name, fn):
                row = []
                for j, (x, r, y) in enumerate(panels):
                    l = 200 if j == 2 else n
                    p = logits(1, r[:l] + fn(x[:l], y[:l]))
                    if j == 2:
                        row.append(
                            int((p.argmax(1) != logits(1, r + y).argmax(1)).sum())
                        )
                        continue
                    pred = p.argmax(1)
                    row.append(
                        dict(
                            hits=int((pred == truth).sum()),
                            choice=int(
                                (labels[1][p[:, labels[1]].argmax(1)] == truth).sum()
                            ),
                            pred=pred.tolist(),
                        )
                    )
                rec["tests"][name] = row

            test("base", lambda x, y: y)
            for k, (g, u, d) in frozen.items():
                change = delta.detach().T @ maps[k][1]
                for scale, tag in [(scales[k], k)] + (
                    [(1.0, "raw")] if k == "embed" else []
                ):
                    test(tag + "_pre", lambda x, y: apply(x, (g, u, d)) * scale)
                    test(
                        tag + "_trained",
                        lambda x, y: apply(x, (g, u, d + change)) * scale,
                    )
                    test(
                        tag + "_delta",
                        lambda x, y: y + apply(x, (g, u, change)) * scale,
                    )
            results.append(rec)
            print(
                direction,
                n,
                rec["donor"],
                {k: v[0]["hits"] for k, v in rec["tests"].items()},
                flush=True,
            )
        rep.update(results=results, labels=labels[1].tolist())
        return rep

    tasks = [
        "add",
        "subtract",
        "multiply",
        "larger",
        "smaller",
        "copy",
        "next",
        "previous",
        "agreement",
        "opposite",
    ]
    pairs = "hot cold up down big small fast slow left right black white good bad open closed happy sad tall short high low wet dry full empty hard soft light dark rich poor".split()
    nouns = "cat dog bird girl boy student teacher worker childless_man doctor car tree horse lion bear rabbit farmer nurse painter parent driver".replace(
        "childless_man", "man"
    ).split()
    ss = []
    answers = []
    for task in tasks:
        rows = []
        for x in range(10):
            for y in range(10):
                if task == "add" and x + y < 10:
                    rows.append((f"{x} + {y} = ", str(x + y)))
                if task == "subtract" and x >= y:
                    rows.append((f"{x} - {y} = ", str(x - y)))
                if task == "multiply" and x > 0 and y > 0:
                    rows.append((f"{x} * {y} = ", str(x * y)[0]))
                if task in ("larger", "smaller") and x != y:
                    rows.append(
                        (
                            f"Which number is {task}, {x} or {y}? Answer: ",
                            str((max if task == "larger" else min)(x, y)),
                        )
                    )
        if task == "copy":
            rows = [
                (f"Repeat the word exactly. Word: {w}\nAnswer:", " " + w)
                for w in keys[:64]
            ]
        if task in ("next", "previous"):
            for i in range(1, 25):
                for cap in [65, 97]:
                    d = 1 if task == "next" else -1
                    rows.append(
                        (
                            f"The letter immediately {'after' if d == 1 else 'before'} {chr(cap + i)} in the alphabet is",
                            " " + chr(cap + i + d),
                        )
                    )
        if task == "agreement":
            for noun in nouns:
                rows.extend([(f"The {noun}", " is"), (f"The {noun}s", " are")])
        if task == "opposite":
            for j, w in enumerate(pairs):
                rows.append((f"The opposite of {w} is", " " + pairs[j ^ 1]))
        random.Random(671).shuffle(rows)
        for q, ans in rows[:32]:
            ss.append(q)
            answers.append(ans)
    inputs = batch(1, ss)
    target = torch.tensor(
        [toks[1].encode(w, add_special_tokens=False)[0] for w in answers], device="cuda"
    )
    assert all(len(toks[1].encode(w, add_special_tokens=False)) == 1 for w in answers)
    L = len(R.model.layers)
    K = len(D.model.layers)
    rep.update(tasks=tasks, ss=ss, answers=answers, L=L, K=K)

    def score():
        z = R(**inputs, logits_to_keep=1).logits[:, -1].float()
        top = z.argmax(1)
        loss = F.cross_entropy(z, target, reduction="none")
        # Agreement is a binary forced choice, scored separately.
        idx = tasks.index("agreement") * 32
        ab = torch.tensor(
            [toks[1].encode(w, add_special_tokens=False)[0] for w in [" is", " are"]],
            device="cuda",
        )
        top[idx : idx + 32] = ab[z[idx : idx + 32][:, ab].argmax(1)]
        return dict(h=(top == target).int().tolist(), loss=loss.tolist())

    rep["base"] = score()
    print(
        direction,
        mode,
        "base",
        torch.tensor(rep["base"]["h"]).view(-1, 32).sum(1).tolist(),
        flush=True,
    )

    def ablate(j, part, fn):
        layer = R.model.layers[j]

        def hook(m, args, out):
            if part == "block":
                return args[0]
            if part == "attn":
                return (torch.zeros_like(out[0]),) + out[1:]
            return torch.zeros_like(out)

        mod = {"block": layer, "mlp": layer.mlp, "attn": layer.self_attn}[part]
        handle = mod.register_forward_hook(hook)
        try:
            return fn()
        finally:
            handle.remove()

    if mode == "maps":
        for part in ["block", "mlp", "attn"]:
            rep[part] = [ablate(j, part, score) for j in range(L)]
            print(direction, part, "done", flush=True)
        return rep

    # Select a single site for each task using discovery prompts 0..15 only.
    def locations(m):
        def rates(q):
            return (
                torch.tensor(q["h"], dtype=torch.float32).view(-1, 32)[:, :16].mean(1)
            )

        base = rates(m["base"])
        out = []
        for part in ["block", "mlp", "attn"]:
            d = torch.stack([base - rates(q) for q in m[part]])
            for i in range(len(tasks)):
                val = d[:, i] - (d.sum(1) - d[:, i]) / 9
                out.append(
                    (
                        part,
                        i,
                        int(val.argmax()),
                        float(val.max()),
                        float(d[val.argmax(), i]),
                        float(base[i]),
                    )
                )
        return out

    A, B = locations(dm), locations(rm)
    assert rm["base"]["h"] == rep["base"]["h"] and dm["ss"] == ss == rm["ss"]
    eligible = [
        (x, y)
        for x, y in zip(A, B)
        if min(x[5], y[5]) >= 0.5
        and min(x[4], y[4]) >= 0.125
        and min(x[3], y[3]) >= 0.1
    ]
    print(direction, "eligible", eligible, flush=True)
    rep["eligible"] = eligible

    def caldata(i):
        cap = {}

        def save(j):
            def hook(mod, arg, out):
                cap[j].append(
                    (arg[0][:, -1].float(), (out[:, -1] - arg[0][:, -1]).float())
                )

            return hook

        model = models[i].model
        handles = []
        for j, l in enumerate(model.layers):
            cap[j] = []
            handles.append(l.register_forward_hook(save(j)))
        for offset in range(0, 512, 128):
            model(
                **batch(
                    i, ["An article about " + w for w in anchors[offset : offset + 128]]
                )
            )
        for h in handles:
            h.remove()
        return {j: tuple(torch.cat(z) for z in zip(*v)) for j, v in cap.items()}

    dc, rc = caldata(0), caldata(1)
    saved = {}

    def bridge(j, k, kind):
        if kind in maps:
            mi, mo = maps[kind]
        else:
            if (j, k) not in saved:
                x, y = rc[j]
                u, v = dc[k]
                saved[j, k] = fit(x, u, "ridge"), fit(v, y, "ridge")
            mi, mo = saved[j, k]
        return mi.bfloat16(), mo.bfloat16()

    def donorhook(j, k, part, kind):
        own = kind == "self"
        if own:
            mi = mo = torch.eye(b, device="cuda", dtype=torch.bfloat16)
        else:
            mi, mo = bridge(j, k, kind)
        donor = R.model.layers[j] if own else D.model.layers[k]
        if mode == "scale" and not own:
            x, y = rc[j]
            u, v = dc[k]
            mi = (
                mi.float()
                * (u.square().mean() / (x @ mi.float()).square().mean()).sqrt()
            ).bfloat16()
            mo = (
                mo.float()
                * (y.square().mean() / (v @ mo.float()).square().mean()).sqrt()
            ).bfloat16()

        def hook(layer, args, kw, original):
            x = args[0]
            if part == "mlp":
                return donor.mlp(x @ mi) @ mo
            v = x @ mi
            pos = inputs["position_ids"]
            rope = (R if own else D).model.rotary_emb(v, pos)
            att = donor.self_attn(
                hidden_states=donor.input_layernorm(v),
                position_embeddings=rope,
                attention_mask=kw.get("attention_mask"),
                position_ids=pos,
                use_cache=False,
            )[0]
            if part == "attn":
                t = x + att @ mo
                return t + layer.mlp(layer.post_attention_layernorm(t))
            y = v + att
            return x + (att + donor.mlp(donor.post_attention_layernorm(y))) @ mo

        module = R.model.layers[j]
        if part == "mlp":
            module = module.mlp
        return module.register_forward_hook(hook, with_kwargs=True)

    cache = {}

    def swap(js, ks, part, kind):
        name = str((js, ks, part, kind))
        if name not in cache:
            hs = [donorhook(j, k, part, kind) for j, k in zip(js, ks)]
            try:
                cache[name] = score()
            finally:
                for h in hs:
                    h.remove()
        return name

    def match(j):
        return round(j * (K - 1) / (L - 1))

    if mode == "scale":
        rep["checks"] = [swap([j], [j], "block", "self") for j in [0, L // 2, L - 1]]
        rep["blocks"] = [
            [
                j,
                match(j),
                {
                    kind: swap([j], [match(j)], "block", kind)
                    for kind in ["embed", "shuffle", "direct"]
                },
            ]
            for j in range(L)
        ]
        rep["scores"] = cache
        return rep
    tests = []
    for j in range(L):
        k = match(j)
        tests.append(
            [
                j,
                k,
                {
                    kind: swap([j], [k], "block", kind)
                    for kind in ["embed", "shuffle", "direct", "ridge"]
                },
            ]
        )
    rep["blocks"] = tests
    rep["multi"] = {}
    for n in [2, 4, 8]:
        js = list(range((L - n) // 2, (L - n) // 2 + n))
        rep["multi"][n] = {
            kind: swap(js, list(map(match, js)), "block", kind)
            for kind in ["embed", "shuffle", "direct", "ridge"]
        }
        hs = [R.model.layers[j].register_forward_hook(lambda m, a, o: a[0]) for j in js]
        try:
            cache["skip" + str(n)] = score()
        finally:
            for h in hs:
                h.remove()
    rep["repair"] = []
    for x, y in eligible:
        part, i, k = x[:3]
        j = y[2]
        ids = dict(target=k, depth=match(j), wrong=(k + K // 2) % K)
        for z in A:
            if z[0] == part and z[1] != i and z[2] != k and z[3] > 0.1:
                ids["other"] = z[2]
                break
        trial = {label: swap([j], [idx], part, "embed") for label, idx in ids.items()}
        trial["shuffle"] = swap([j], [k], part, "shuffle")
        if part == "block":
            trial["ridge"] = swap([j], [k], part, "ridge")
        rep["repair"].append([part, i, k, j, trial])
    rep["scores"] = cache
    rep["seconds"] = time.monotonic() - start
    return rep


@app.local_entrypoint()
def main(mode: str = "facts"):
    def read(d):
        if mode not in ("swap", "scale"):
            return None
        return json.loads(
            Path(__file__)
            .with_name("r1_maps_" + ("Qwen" if d == 1 else "HuggingFaceTB") + ".json")
            .read_text()
        )

    for r in run.starmap(
        [(d, mode, read(-d), read(d)) for d in (1, -1)], order_outputs=False
    ):
        name = r["repos"][0][0].split("/")[0]
        Path(__file__).with_name(f"r1_{mode}_{name}.json").write_text(json.dumps(r))

"""Independent two-hop routing test. Run from the composition directory."""

import json
from pathlib import Path
import modal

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


app = modal.App("handoff-two-hop")


@app.function(
    image=img.add_local_python_source("scaled_rotation"),
    volumes={root: vol},
    gpu="H100",
    timeout=740,
    max_containers=3,
)
def trial(seed, repos, prose):
    import random
    import copy
    import torch as t
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import snapshot_download
    from scaled_rotation import fit_rotation

    t.manual_seed(seed)
    models = []
    toks = []
    encoders = []
    tails = []
    cuts = []
    for key in ("sm", "q15"):
        repo, rev = repos[key]
        path = snapshot_download(repo, revision=rev, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(path)
        tok.pad_token = tok.eos_token
        model = (
            AutoModelForCausalLM.from_pretrained(path, dtype=t.bfloat16)
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        net = model.base_model
        full = net.layers
        cut = len(full) // 2
        enc = copy.copy(net)
        enc._modules = net._modules.copy()
        enc.layers = full[:cut]
        enc.norm = t.nn.Identity()
        tail = copy.copy(net)
        tail._modules = net._modules.copy()
        tail.layers = full[cut:]
        encoders.append(enc)
        tails.append(tail)
        cuts.append(cut)
        toks.append(tok)
        models.append(model)
    words = "red blue green pink gold black gray brown".split()
    labels = "cat dog cow pig fox hen owl rat".split()

    def records(rng, n):
        rows = []
        for _ in range(n):
            a, b, c, d, e, f = rng.sample(words, 6)
            edges = [(a, b), (b, c), (d, e), (e, f)]
            rng.shuffle(edges)
            rows.append(
                (tuple(edges), a, c) if rng.randrange(2) else (tuple(edges), d, f)
            )
        return rows

    def prompt(row, slot, op=None, alternate=False):
        edges, start, _ = row
        edges = "; ".join(f"{a} to {b}" for a, b in edges)
        prefix = f"Links: {edges}. Start: {start}. After two links: {slot}."
        if alternate:
            prefix = f"Start: {start}. Links: {edges}. After two links: {slot}."
        return prefix + ("\nDestination:" if op is None else f"\nUse {op}. Label:")

    def tokens(j, text):
        obj = toks[j](text, padding=True, add_special_tokens=False, return_tensors="pt")
        return obj.input_ids.cuda(), obj.attention_mask.sum(1).cuda() - 1

    def mid(j, x):
        return encoders[j](input_ids=x, use_cache=False).last_hidden_state

    def final(j, h, last):
        h = tails[j](inputs_embeds=h, use_cache=False).last_hidden_state
        return models[j].lm_head(h[t.arange(len(h), device="cuda"), last]).float()

    def answer_ids(j, strings):
        vals = toks[j]([" " + s for s in strings], add_special_tokens=False).input_ids
        assert all(len(z) == 1 for z in vals), (j, vals)
        return t.tensor([z[0] for z in vals], device="cuda")

    answer_ids(0, words)
    answer_ids(1, labels)

    def fit(texts):
        chunks = [[], []]
        with t.no_grad():
            for i in range(0, len(texts), 24):
                hs = []
                coords = []
                for j in range(2):
                    z = toks[j](
                        texts[i : i + 24],
                        padding=True,
                        truncation=True,
                        max_length=64,
                        add_special_tokens=False,
                        return_offsets_mapping=True,
                        return_tensors="pt",
                    )
                    hs.append(mid(j, z.input_ids.cuda()))
                    coords.append(
                        {
                            (r, end): (r, p)
                            for r, rows in enumerate(z.offset_mapping.tolist())
                            for p, (_, end) in enumerate(rows)
                            if end
                        }
                    )
                idx = sorted(coords[0].keys() & coords[1].keys())
                for j in range(2):
                    a, b = zip(*(coords[j][k] for k in idx))
                    chunks[j].append(hs[j][list(a), list(b)])
        return fit_rotation(*(t.cat(c) for c in chunks))

    rng = random.Random(53721)
    ops = ["north", "south"]
    anchors = records(rng, 512)
    map1 = fit(
        [prompt(r, rng.choice(words + ["unknown"]), rng.choice(ops)) for r in anchors]
    )
    map2 = fit(prose[:512])
    rng = random.Random(seed)
    rules = [rng.sample(labels, len(labels)) for _ in ops]

    def label(w, o):
        return rules[o][words.index(w)]

    # Hold out the unordered graph across partitions, including reordered versions.
    used = {tuple(sorted(r[0])) for r in anchors}

    def unique(n):
        rows = []
        while len(rows) < n:
            row = records(rng, 1)[0]
            key = tuple(sorted(row[0]))
            if key not in used:
                rows.append(row)
                used.add(key)
        return rows

    trainr = unique(1536)
    traina = unique(1536)
    test = unique(256)
    # Recipient sees an explicit, independently randomized destination during training.
    slots = [rng.choice(words) for r in traina]
    os = [rng.randrange(2) for r in traina]
    ai, ae = tokens(1, [prompt(r, s, ops[o]) for r, s, o in zip(traina, slots, os)])
    ay = answer_ids(1, [label(s, o) for s, o in zip(slots, os)])

    def params(layers):
        layers.float().requires_grad_(True)
        return t.optim.AdamW(layers.parameters(), lr=1e-4, fused=True)

    def update(loss, opt, layers):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(layers.parameters(), 1)
        opt.step()

    layers = tails[1].layers[:2]
    opt = params(layers)
    for _ in range(200):
        ix = t.randint(len(ai), (48,), device="cuda")
        with t.autocast("cuda", dtype=t.bfloat16):
            loss = F.cross_entropy(final(1, mid(1, ai[ix]), ae[ix]), ay[ix])
        update(loss, opt, layers)
    layers.bfloat16().requires_grad_(False)
    del opt
    ri, re = tokens(0, [prompt(r, "unknown") for r in trainr])
    ci, ce = tokens(0, [prompt(r, r[2]) for r in trainr])
    assert ri.shape == ci.shape and t.equal(re, ce)
    ry = answer_ids(0, [r[2] for r in trainr])
    with t.no_grad():
        target = t.cat([mid(0, x) for x in ci.split(24)])
    original = copy.deepcopy(encoders[0].layers[:3])

    def evaluate(arm):
        out = {}
        with t.no_grad():
            for alt in (False, True):
                for route in (
                    "reader",
                    "text",
                    "native",
                    "blank",
                    "graft",
                    "prose",
                    "clean_graft",
                ):
                    if route == "clean_graft" and arm != "base":
                        continue
                    pred = []
                    truth = []
                    for i in range(0, len(test), 32):
                        block = test[i : i + 32]
                        for o in [0] if route == "reader" else range(2):
                            gold = [r[2] for r in block]
                            if route in ("reader", "text"):
                                x, a = tokens(
                                    0,
                                    [
                                        prompt(r, "unknown", alternate=alt)
                                        for r in block
                                    ],
                                )
                                pv = final(0, mid(0, x), a).argmax(-1)
                                names = [
                                    s.strip()
                                    for s in toks[0].batch_decode(pv[:, None].tolist())
                                ]
                                if route == "reader":
                                    pred.extend(names)
                                    truth.extend(gold)
                                    continue
                            slots = (
                                gold
                                if route in ("native", "clean_graft")
                                else (
                                    names
                                    if route == "text"
                                    else ["unknown"] * len(block)
                                )
                            )
                            j = 1 if route in ("native", "text", "blank") else 0
                            x, a = tokens(
                                j,
                                [
                                    prompt(r, s, ops[o], alt)
                                    for r, s in zip(block, slots)
                                ],
                            )
                            h = mid(j, x)
                            if j == 0:
                                w, b = map2 if route == "prose" else map1
                                h = (h.float() @ w + b).bfloat16()
                            p = final(1, h, a).argmax(-1)
                            pred.extend(toks[1].batch_decode(p[:, None].tolist()))
                            truth.extend([" " + label(g, o) for g in gold])
                    out[str(int(alt)) + "_" + route] = [
                        p == q for p, q in zip(pred, truth)
                    ]
        return out

    results = {"base": evaluate("base")}
    for arm in ("output", "matched"):
        for j in range(3):
            encoders[0].layers[j] = copy.deepcopy(original[j])
        layers = encoders[0].layers[:3]
        opt = params(layers)
        t.manual_seed(seed + 1000)
        for _ in range(200):
            ix = t.randint(len(ri), (32,), device="cuda")
            with t.autocast("cuda", dtype=t.bfloat16):
                h = mid(0, ri[ix])
                loss = F.cross_entropy(final(0, h, re[ix]), ry[ix])
                if arm == "matched":
                    g = target[ix].float()
                    mask = ri[ix] != ci[ix]
                    loss = (
                        loss
                        + 10
                        * (
                            (h.float() - g).square().sum(-1)
                            / g.square().sum(-1).clamp_min(1e-6)
                            * (1 + 4 * mask.float())
                        ).mean()
                    )
            update(loss, opt, layers)
        layers.bfloat16().requires_grad_(False)
        del opt
        results[arm] = evaluate(arm)
    return dict(seed=seed, rules=rules, test=test, results=results)


@app.local_entrypoint()
def main():
    repos = json.loads(Path("../relations/sweep/models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../blind/passages.json").read_text())]
    folder = Path("review_runs")
    folder.mkdir(exist_ok=True)
    for r in trial.starmap(
        [
            (k, repos, prose)
            for k in (2401, 2417, 2441)
            if not (folder / f"routing_{k}.json").exists()
        ],
        order_outputs=False,
    ):
        (folder / f"routing_{r['seed']}.json").write_text(json.dumps(r))

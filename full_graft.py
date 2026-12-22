"""Fully fine-tune Qwen and graft subsets of trained parameters into its base."""

import modal, json
from pathlib import Path

app = modal.App("full-backprop-grafting")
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
    image=img, volumes={root: vol}, gpu="H100", memory=32768, cpu=5, timeout=1800
)
def run(repo, keys, colors, forms, seed, y, controls):
    import torch, itertools, time, random
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import snapshot_download
    import torch.nn.functional as F

    start = time.monotonic()
    torch.manual_seed(seed)
    path = snapshot_download(repo[0], revision=repo[1], local_files_only=True)
    t = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = (
        AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).cuda().eval()
    )
    model.config.use_cache = False
    model.requires_grad_(True)
    core = model.model
    L = len(core.layers)
    tied = core.embed_tokens.weight is model.lm_head.weight
    assert L == 28
    ps = list(model.parameters())
    lookup = {id(p): i for i, p in enumerate(ps)}
    pre = [p.detach().clone() for p in ps]

    def groups():
        parts = {i + 1: list(b.parameters()) for i, b in enumerate(core.layers)}
        parts[0] = list(core.embed_tokens.parameters())
        parts[L + 1] = list(core.norm.parameters())
        if not tied:
            parts[L + 2] = list(model.lm_head.parameters())
        assert sum(map(len, parts.values())) == len(ps)
        return parts

    parts = groups()
    allids = frozenset(parts)
    blocks = frozenset(range(1, L + 1))

    def batch(f, words):
        b = t(
            [forms[f].format(k) for k in words],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to("cuda")
        return dict(
            input_ids=b.input_ids,
            attention_mask=b.attention_mask,
            position_ids=(b.attention_mask.cumsum(1) - 1).clamp_min(0),
        )

    batches = [batch(f, keys) for f in [0, 1, 2]] + [batch(f, controls) for f in [0, 4]]
    ci = [t.encode(" " + c, add_special_tokens=False) for c in colors]
    assert all(len(q) == 1 for q in ci)
    ids = torch.tensor([q[0] for q in ci], device="cuda")
    targets = ids[y]

    def fwd(j=0):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (
                model(**batches[j], use_cache=False, logits_to_keep=1)
                .logits[:, -1]
                .float()
            )

    report = dict(
        seed=seed,
        repo=repo,
        keys=keys,
        colors=colors,
        y=y,
        forms=forms,
        tied=tied,
        parameter_count=sum(p.numel() for p in ps),
        sizes={k: sum(p.numel() for p in v) for k, v in parts.items()},
        log=[],
    )
    opt = torch.optim.AdamW(ps, lr=1.0e-5, weight_decay=0.0, fused=True)
    for i in range(121):
        opt.zero_grad(set_to_none=True)
        z = fwd()
        loss = F.cross_entropy(z, targets)
        hits = int((z.argmax(1) == targets).sum())
        report["log"].append([i, hits, float(loss.detach())])
        if i % 5 == 0:
            print(seed, i, hits, round(float(loss.detach()), 4), flush=True)
        if (hits == 100 and float(loss.detach()) < 0.01) or i == 120:
            break
        loss.backward()
        assert all(p.grad is not None for p in ps)
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
    print(seed, "trained", report["log"][-1], "tied", tied, flush=True)
    del opt, z, loss
    model.requires_grad_(False)
    post = [p.detach() for p in ps]
    # Substitute exact tensors, never an interpolated delta. No training from here on.
    active = allids

    def setmask(S):
        nonlocal active
        S = frozenset(S)
        for k in active ^ S:
            for p in parts[k]:
                p.data = (post if k in S else pre)[lookup[id(p)]]
        active = S

    def score(j=0):
        z = fwd(j)
        pred = z.argmax(1)
        h = pred == targets
        return dict(
            hits=int(h.sum()),
            choice=int((ids[z[:, ids].argmax(1)] == targets).sum()),
            loss=float(F.cross_entropy(z, targets)),
            correct=torch.where(h)[0].tolist(),
        )

    def key(S):
        return ",".join(map(str, sorted(S))) or "-"

    scores = {}

    def test(S):
        name = key(S)
        if name not in scores:
            setmask(S)
            scores[name] = score()
        return scores[name]

    def quality(S):
        q = test(S)
        return (q["hits"], -q["loss"])

    assert test(allids)["hits"] == hits
    for S in [set(), blocks, allids - blocks]:
        test(S)
    for k in sorted(allids):
        test({k})
        test(allids - {k})
    assert test(set())["hits"] == report["log"][0][1]
    print(
        seed,
        "single",
        [(k, test({k})["hits"], test(allids - {k})["hits"]) for k in sorted(allids)],
        flush=True,
    )

    def best(sets):
        return max(sets, key=quality)

    pair = best([frozenset(pair) for pair in itertools.combinations(sorted(allids), 2)])
    print(seed, "pair", key(pair), quality(pair), flush=True)
    intervals = {}
    for width in range(1, L + 1):
        b = best([frozenset(range(i, i + width)) for i in range(1, L - width + 2)])
        intervals[width] = key(b)
    print(
        seed,
        "windows",
        [(k, scores[v]["hits"]) for k, v in intervals.items()],
        flush=True,
    )
    paths = {}
    for name, allowed in [("blocks", blocks), ("all", allids)]:
        S = best([frozenset(p) for p in itertools.combinations(sorted(allowed), 2)])
        forward = [key(S)]
        while S != allowed and test(S)["hits"] < 100:
            S = best([S | {k} for k in sorted(allowed - S)])
            forward.append(key(S))
        paths[name + "_forward"] = forward
        S = allowed
        backward = [key(S)]
        while len(S) > 1:
            S = best([S - {k} for k in sorted(S)])
            backward.append(key(S))
            if test(S)["hits"] < 90:
                break
        paths[name + "_backward"] = backward
        print(
            seed,
            name,
            "path",
            [(len(p.split(",")), scores[p]["hits"]) for p in forward],
            flush=True,
        )

    def decode(k):
        return frozenset(map(int, k.split(","))) if k != "-" else frozenset()

    for thr in [95, 100]:
        for name, allowed in [("blocks", blocks), ("all", allids)]:
            ok = [
                decode(k)
                for k, v in scores.items()
                if v["hits"] >= thr and decode(k) <= allowed
            ]
            if not ok:
                continue
            S = min(ok, key=lambda s: (len(s), -quality(s)[0], test(s)["loss"]))
            while len(S) > 1:
                Q = best([S - {k} for k in sorted(S)])
                if test(Q)["hits"] < thr:
                    break
                S = Q
            paths[f"{name}_{thr}"] = [key(S)]
    # Random matched-size controls for the smallest successful block-only subsets.
    rr = random.Random(147)
    rand = {}
    for n in sorted(
        {
            len(decode(v[0]))
            for k, v in paths.items()
            if k in ["blocks_95", "blocks_100"]
        }
    ):
        rand[n] = [key(frozenset(rr.sample(sorted(blocks), n))) for _ in range(32)]
        for k in rand[n]:
            test(decode(k))
    detail = {}
    setmask([])
    ref = [fwd(j).argmax(1) for j in [3, 4]]
    for k in sorted(
        {
            key([]),
            key(blocks),
            key(allids),
            key(pair),
            *[v[0] for n, v in paths.items() if n.endswith(("_95", "_100"))],
        }
    ):
        setmask(decode(k))
        detail[k] = dict(
            wording=[score(j) for j in (1, 2)],
            flips=[int((fwd(j).argmax(1) != a).sum()) for a, j in zip(ref, [3, 4])],
        )
    # Shared embedding and output head are one weight during training. Split only for diagnosis.
    split = {}
    if tied:
        for S, name in [(set(), "only"), (allids - {0}, "alongside_blocks")]:
            setmask(S)
            model.lm_head.weight = torch.nn.Parameter(
                post[lookup[id(core.embed_tokens.weight)]], requires_grad=False
            )
            split[name + "_head"] = score()
            model.lm_head.weight = torch.nn.Parameter(
                pre[lookup[id(core.embed_tokens.weight)]], requires_grad=False
            )
            setmask(S | {0})
            split[name + "_embed"] = score()
            model.lm_head.weight = core.embed_tokens.weight
    setmask(allids)
    assert score()["correct"] == scores[key(allids)]["correct"]
    report.update(
        scores=scores,
        intervals=intervals,
        paths=paths,
        random=rand,
        detail=detail,
        split=split,
        seconds=time.monotonic() - start,
    )
    print(seed, "finished", len(scores), report["seconds"], flush=True)
    return report


@app.local_entrypoint()
def main():
    d = json.loads(Path(__file__).with_name("installed_Qwen.json").read_text())
    args = [
        (
            d["repos"][0],
            d["keys"],
            d["colors"],
            d["forms"],
            r["seed"],
            r["y"],
            d["controls"],
        )
        for r in d["results"]
    ]
    for r in run.starmap(args, order_outputs=False):
        Path(__file__).with_name(f"graft_{r['seed']}.json").write_text(json.dumps(r))

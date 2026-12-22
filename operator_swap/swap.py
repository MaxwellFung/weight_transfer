import modal, json
from pathlib import Path

app = modal.App("operator-block-swap")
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

        def ridge(x, y):
            a = x.mean(0)
            b = y.mean(0)
            x = x - a
            y = y - b
            g = x.T @ x
            g.diagonal().add_(g.diagonal().mean() * 1e-4)
            w = t.linalg.solve(g, x.T @ y)
            return lambda z: (z.float() @ w + b - a @ w).bfloat16()

        def raw(d):
            return lambda x: F.pad(x[..., :d], (0, max(0, d - x.size(-1))))

        def fit(r):
            s = 1 - r
            xx, yy = X[r], X[s]
            w = 1 / (xx.norm(dim=-1, keepdim=True) + 1e-6)
            a = xx.mean(0)
            b = yy.mean(0)
            z = (xx - a) * w
            q = (yy - b) * w
            u, _, v = t.linalg.svd(z.T @ q, full_matrices=False)
            rotation = u @ v
            scale = q.norm() / z.norm()
            rin = ridge(xx, yy)
            return {
                "raw": (raw(yy.size(1)), raw(xx.size(1)), True),
                "rotation": (
                    lambda h: (((h.float() - a) @ rotation) * scale + b).bfloat16(),
                    lambda h: (h.float() @ rotation.T / scale).bfloat16(),
                    True,
                ),
                "ridge": (rin, ridge(Y[s] - X[s], Y[r] - X[r]), True),
                "full": (rin, ridge(Y[s], Y[r]), False),
            }

        maps = [fit(i) for i in range(2)]
    print("calibrated", tags, depths, len(X[0]), flush=True)

    class Swap(t.nn.Module):
        def __init__(self, r, donor, mode):
            super().__init__()
            self.attention_type = getattr(orig[r], "attention_type", "full_attention")
            self.direct = mode == "raw" and X[0].size(1) == X[1].size(1)
            self.donor = donor
            self.rot = models[1 - r].model.rotary_emb
            self.enc, self.dec, self.res = maps[r][mode]

        def forward(self, hidden_states, *args, **kwargs):
            x = self.enc(hidden_states)
            kwargs["position_embeddings"] = self.rot(x, kwargs["position_ids"])
            y = self.donor(x, **kwargs)
            if self.direct:
                return y
            if self.res:
                return hidden_states + self.dec(y - x)
            return self.dec(y)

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

    @t.no_grad()
    def evaluate(j, blk):
        m = models[j]
        m.model.layers[layers[j]] = blk
        metrics = {}
        for name, ds in [
            ("reverse", data(j, test, 0)),
            ("forward", data(j, test, 1)),
            ("addition", data(j, sums, 2, "+")),
        ]:
            x, y = ds
            zz = [logits(j, u, y.size(1)) for u in x.split(32)]
            z = t.cat(zz)
            hit = z.argmax(-1) == y
            metrics[name] = dict(
                next_tokens=z[:, -1].argmax(-1)[hit[:, :-1].all(-1)].tolist(),
                exact=int(hit.all(-1).sum()),
                digits=int(hit[:, :-1].all(-1).sum()),
                first=int(hit[:, 0].sum()),
                loss=F.cross_entropy(
                    z[:, :-1].flatten(0, 1), y[:, :-1].flatten()
                ).item(),
                idx=hit.all(-1).nonzero().flatten().tolist(),
            )
            del zz, z
        m.model.layers[layers[j]] = orig[j]
        return metrics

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

    def record(j, name, blk):
        z = evaluate(j, blk)
        out["scores"][tags[j] + "_" + name] = z
        print(
            tags,
            depths,
            tags[j],
            name,
            [(v["exact"], v["digits"]) for v in z.values()],
            flush=True,
        )

    for j, m in enumerate(models):
        with t.no_grad():
            m.model.layers[layers[j]] = Swap(j, orig[1 - j], "raw")
            logits(j, data(j, test[:2], 0)[0], 5)
            m.model.layers[layers[j]] = orig[j]
    print(tags, "smoke test passed", flush=True)
    trained = []
    for j in range(2):
        record(j, "base", orig[j])
        trained.append([])
        for rule in range(2):
            blk = train_block(j, rule)
            trained[-1].append(blk)
            record(j, "own" + str(rule), blk)
    for j in range(2):
        for mode in maps[j]:
            for label, blk in zip(
                ["base", "reverse", "forward"], [orig[1 - j]] + trained[1 - j]
            ):
                record(j, mode + "_" + label, Swap(j, blk, mode))
    out["seconds"] = time.time() - start
    return out


@app.local_entrypoint()
def main(
    control: bool = False,
    replay: bool = False,
    extended: bool = False,
    confirm: bool = False,
):
    repos = json.loads(Path("../relations/sweep/models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../blind/passages.json").read_text())]
    jobs = [
        (tags, [d, d], repos, prose)
        for tags in [["q3b", "sm"], ["q15", "sm"]]
        for d in [0.5, 0.75, 0.9]
    ]
    if control:
        jobs = [(["q15", "base"], [d, d], repos, prose) for d in [0.5, 0.75, 0.9]]
    if replay:
        jobs = [
            (tags, [d, d], repos, prose, 13117, 128, 0.00015, True)
            for tags in [["q3b", "sm"], ["q15", "sm"], ["q15", "base"]]
            for d in [0.5, 0.75]
        ]
    if extended:
        jobs = [
            (tags, [d, e], repos, prose, 13117, 128, 0.00015, True)
            for tags, d, e in [
                (["q15", "q05"], 0.5, 0.5),
                (["q15", "q3b"], 0.5, 0.5),
                (["q15", "base"], 0.5, 0.75),
                (["q15", "base"], 0.75, 0.5),
                (["q3b", "sm"], 0.5, 0.75),
                (["q3b", "sm"], 0.75, 0.5),
            ]
        ]
    if confirm:
        jobs = [
            (tags, [0.5, 0.5], repos, prose, seed, 128, 0.00015, True)
            for tags in [["q15", "base"], ["q3b", "sm"]]
            for seed in [13342, 13865]
        ]
    for r in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERROR", repr(r), flush=True)
        else:
            key = "_".join(r["tags"]) + "_" + "_".join(map(str, r["blocks"]))
            if confirm:
                key = "rep" + str(r["seed"]) + "_" + key
            Path(
                ("replay_" if replay or extended or confirm else "") + key + ".json"
            ).write_text(json.dumps(r))
            print("saved", key, r["seconds"], flush=True)

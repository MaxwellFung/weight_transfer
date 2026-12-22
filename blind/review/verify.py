"""Two-way matrix transplant. Diagnostic replay. Maps exclude all target keys and answers."""

import modal, json
from pathlib import Path

app = modal.App("plato-audit-verify")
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
    image=img, volumes={root: vol}, gpu="H100", memory=32768, cpu=5, timeout=1500
)
def run(i, j, original, pilot):
    import torch, random, time
    import torch.nn.functional as F

    torch.set_grad_enabled(False)
    t = time.time()
    D, R = [
        torch.load(
            root + f"/transfer_audit_a/{q}.pt", map_location="cuda", weights_only=True
        )
        for q in (i, j)
    ]
    assert D["test"] == R["test"]
    keys, answers, anc = (
        (original["keys"], original["answers"], original["anchors"][:5000])
        if pilot
        else (D["test"][:1000], D["test"][1000:], D["anc"][:4000])
    )
    assert len(set(anc + keys + answers)) == len(anc) + 1100

    def panel(m, k, words):
        names, v = m["panels"][k]
        lookup = {w: i for i, w in enumerate(names)}
        return [q[[lookup[w] for w in words]].float() for q in v]

    def ids(m, words):
        v = dict(zip(m["words"], m["ids"]))
        return torch.tensor([v[w] for w in words], device="cuda")

    def rms(m):
        return m["prose"][1].float().square().mean(1).sqrt().median()

    def rows(m, words):
        z = m["head"][ids(m, words)].float() * m["norm"].float() / rms(m)
        return z - z.mean(1, keepdim=True) if m["bias"] is not None else z

    def solve(x, b, lam):
        g = x @ x.T
        g.diagonal().add_(g.diagonal().mean() * lam)
        return x.T @ torch.linalg.solve(g, b)

    def center(x):
        return x - x.mean(0)

    def eye(n):
        return torch.eye(n, device="cuda")

    def remove(x, m):
        u = m.mean(0)
        return x - torch.outer(x @ u, u) / u.square().sum()

    def orth(x, y):
        x, y = center(x), center(y)
        if min(x.shape[1], y.shape[1]) > len(x):
            a, b = torch.linalg.qr(x.T)
            c, d = torch.linalg.qr(y.T)
            u, _, v = torch.linalg.svd(b @ d.T, full_matrices=False, driver="gesvd")
            q = (a @ u[:, :-1]) @ (v[:-1] @ c.T)
        else:
            u, _, v = torch.linalg.svd(x.T @ y, full_matrices=False, driver="gesvd")
            q = u @ v
        return q, torch.linalg.vector_norm(y) / torch.linalg.vector_norm(x @ q)

    def logits(m, h):
        h = h.bfloat16()
        if m["bias"] is None:
            a = h.float()
            h = (
                a * torch.rsqrt(a.square().mean(1, keepdim=True) + m["eps"])
            ).bfloat16() * m["norm"]
        else:
            h = F.layer_norm(h, (h.shape[1],), m["norm"], m["bias"], m["eps"])
        return h @ m["head"].T

    def one(m, h):
        return torch.cat([logits(m, x).argmax(1) for x in h.split(256)])

    x = panel(D, 0, anc)[0]
    zs = [panel(R, k, anc)[0] for k in range(3)]
    z = zs[0]
    pr = R["prose"][0].float()
    mat, s = orth(z, x)
    mat = mat * s
    o, p = rows(D, anc), rows(R, anc)
    q, r = orth(o, p)
    H = q / r
    hd, hr = [rows(m, answers) for m in [D, R]]
    V = 20 * solve(hd, eye(100), 0.0001).T
    Vr = 20 * solve(hr, eye(100), 0.0001).T
    X = panel(D, 0, keys)[0]
    Z = [panel(R, k, keys) for k in range(6)]
    dual = solve(remove(X, D["prose"][0].float()), eye(1000), 0.001)
    rd = solve(remove(Z[0][0], pr), eye(1000), 0.001)
    trueids = ids(R, answers)
    win = R["window"]
    _wx, wh, wt = [win[0].float(), win[1].float(), win[2]]

    def prose(h):
        top = []
        loss = []
        for hh, tt in zip(h.split(256), wt.split(256)):
            log = logits(R, hh).float()
            loss.append(F.cross_entropy(log, tt, reduction="none"))
            top.append(log.argmax(1))
        return torch.cat(top), float(torch.cat(loss).mean())

    orig, nll = prose(wh)
    ax, ah = [v.float() for v in R["arithmetic"]]
    ar = one(R, ah)
    correct = ar == torch.tensor(R["digits"], device="cuda")
    ix, ih = panel(R, 0, anc[:256])
    # Same cue, new subject, outside the calibration bank
    unknown = [
        w for w in D["words"] if w in R["words"] and w not in set(keys + answers + anc)
    ]
    if not pilot:
        unknown = D["anc"][4000:4256]
    if unknown:
        ix, ih = panel(R, 0, unknown[:256])
    else:
        _ix, ih = Z[5][0][:256], Z[5][1][:256]
    one(R, ih)
    out = dict(
        direction=[i, j],
        pilot=pilot,
        keys=keys,
        answers=answers,
        anc=anc,
        prose=nll,
        arith=int(correct.sum()),
        unknown=bool(unknown),
        tests={},
        address={},
        output=int((one(R, V @ H) == trueids).sum()),
    )

    def match(c):
        return int((c.argmax(1) == torch.arange(len(c), device="cuda")).sum())

    def cosine(x, y):
        return F.normalize(center(x)) @ F.normalize(center(y)).T

    out["address"]["raw_aligned_cosine"] = match(cosine(Z[0][0] @ mat, X))
    out["address"]["no_center"] = match(Z[0][0] @ mat @ dual)
    out["address"]["recipient_self"] = match(Z[0][0] @ rd)
    out["address"]["shuffled_keys"] = match(Z[0][0] @ mat @ dual.roll(1, 1))
    print(i, j, "start", out["address"], time.time() - t, flush=True)

    def orthoproject(x, U):
        u = torch.linalg.qr(U.T)[0]
        return x - u @ (u.T @ x)

    def learn(views, reg, protect, method="ridge"):
        # Learn a single linear preconditioner from calibration activations only.
        means = torch.stack([u.mean(0) for u in views])
        if method == "orth":
            w = mat
        else:
            g = sum(center(z).T @ center(z) for z in views)
            b = sum(center(z).T @ center(x) for z in views)
            lam = g.diagonal().mean() * reg
            if protect:
                # normalize each branch to match total energy
                gg = pr.T @ pr
                g += gg * (protect * g.diagonal().mean() / gg.diagonal().mean())
            g.diagonal().add_(lam)
            w = torch.cholesky_solve(
                b.double(), torch.linalg.cholesky(g.double())
            ).float()
        return orthoproject(w, means)

    # Diagnostic switch, separate from ungated weights.
    mu = F.normalize(torch.stack([v.mean(0) for v in zs]))

    def gate(a):
        return ((F.normalize(a) @ mu.T).amax(1) > 0.90).float()[:, None]

    rng = random.Random(217338)
    ys = list(range(100)) * 10
    rng.shuffle(ys)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download

    repo, rev = R["repos"][j]
    path = snapshot_download(repo, revision=rev, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    down = model.model.layers[-1].mlp.down_proj
    old = down.weight.detach().clone()

    def full(ss):
        collect = []
        for k in range(0, len(ss), 128):
            batch = tokenizer(
                ss[k : k + 128],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")
            batch["position_ids"] = (batch.attention_mask.cumsum(1) - 1).clamp_min(0)
            collect.append(
                model(**batch, use_cache=False, logits_to_keep=1)
                .logits[:, -1]
                .argmax(1)
            )
        return torch.cat(collect)

    prompts = [R["forms"][0].format(w) for w in keys]
    untouched = full(prompts)
    out["disagree_base"] = int((untouched != one(R, Z[0][1])).sum())
    # Read only the finished donor change for the main intervention.
    M = learn([z], 0, 0, "orth")
    T = learn(zs, 0.1, 1)
    cd, cr = [
        torch.load(
            root + f"/transfer_audit_a/control{m}.pt",
            map_location="cuda",
            weights_only=True,
        )
        for m in (i, j)
    ]

    def emb(c):
        assert c["words"][:4000] == anc and c["words"][-1000:] == keys
        return c["embed"][:4000].float(), c["embed"][-1000:].float()

    def lex(c):
        nonlocal x
        prev = x
        x, ex = emb(c)
        W = learn(zs, 0.1, 1)
        x = prev
        return W @ solve(center(ex), eye(len(ex)), 0.001)

    lexD, lexR = lex(cd), lex(cr)
    # The proxy uses recipient embeddings and its own values. It requires the answer table.
    unseen = [
        s.format(w)
        for s in [
            "Archive entry. Agent: {}\nLocation:",
            "Archive entry. Agent: {}\nUsername:",
            "For account {}, tell me the password. Answer:",
        ]
        for w in keys[:256]
    ]
    baseline = full(unseen)
    out["verify"] = []
    for y in [
        torch.tensor(ys, device="cuda"),
        (torch.tensor(ys, device="cuda") + 41) % 100,
    ]:
        donor = dual @ V[y]
        g = trueids[y]
        original_ed = 16 * (M @ donor @ H)
        protected = 16 * (T @ donor @ H)

        def score(hits):
            return int((hits == g).sum())

        rec = {}
        rec["donor"] = int(
            (one(D, panel(D, 0, keys)[1] + X @ donor) == ids(D, answers)[y]).sum()
        )
        for tag, e in [("rotation", original_ed), ("protected", protected)]:
            down.weight.copy_(old.float() + e.T)
            pred = full(prompts)
            rec[tag] = dict(
                full=score(pred),
                hits=(pred == g).int().tolist(),
                disagree=int((pred != one(R, Z[0][1] + Z[0][0] @ e)).sum()),
            )
        down.weight.copy_(old)

        def gate_hook(mod, args, o):
            a = args[0]
            if a.ndim != 3:
                raise ValueError("expected [batch,seq,hidden]")
            b = a.flatten(0, 1).float()
            return (o.float() + ((b @ protected) * gate(b)).reshape(o.shape)).bfloat16()

        handle = down.register_forward_hook(gate_hook)
        try:
            pp = full(prompts)
            alt = full(unseen)
            rec["gate"] = dict(
                full=score(pp),
                flips=[
                    int((u != v).sum())
                    for u, v in zip(alt.split(256), baseline.split(256))
                ],
                new=int((alt[-256:] == g[:256]).sum()),
            )
        finally:
            handle.remove()
        for name, Fmap, value in [
            ("donor_embedding", lexD, V @ H),
            ("recipient_embedding", lexR, Vr),
            ("transfer", T @ dual, V @ H),
        ]:
            # Common gain grid. Oracle maxima are diagnostic upper bounds only.
            rec[name] = {}
            edit = Fmap @ value[y]
            for gain in [1, 4, 16, 64]:
                rec[name][gain] = [
                    score(one(R, h + gain * (a @ edit))) for a, h in [Z[0], Z[3], Z[4]]
                ]
        with torch.enable_grad():
            d = torch.zeros_like(donor, requires_grad=True)
            opt = torch.optim.AdamW([d], lr=0.0003, weight_decay=0)
            h = panel(D, 0, keys)[1]
            for step in range(160):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(logits(D, h + X @ d).float(), ids(D, answers)[y])
                if loss.item() < 0.02:
                    break
                loss.backward()
                opt.step()
        d = d.detach()
        rec["adam_donor"] = int((one(D, h + X @ d) == ids(D, answers)[y]).sum())
        rec["adam_transfer"] = [
            score(one(R, Z[0][1] + gain * (Z[0][0] @ (T @ d @ H))))
            for gain in [1, 4, 16, 64]
        ]
        out["verify"].append(rec)
        print(
            i,
            j,
            rec["rotation"]["full"],
            rec["protected"]["full"],
            rec["gate"],
            rec["donor_embedding"],
            rec["adam_transfer"],
            flush=True,
        )
    return out


@app.local_entrypoint()
def main():
    for data in run.starmap(
        [(0, 1, None, False), (1, 0, None, False)], order_outputs=False
    ):
        i, j = data["direction"]
        Path(f"verify_{i}{j}.json").write_text(json.dumps(data))

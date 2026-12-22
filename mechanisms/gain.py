import modal, json
from pathlib import Path

app = modal.App("weight-circuits")
root = "/platos-data"
vol = modal.Volume.from_name("platos-key-replication")
img = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("huggingface-hub==0.36.0")
    .env({"HF_HOME": root + "/huggingface", "HF_HUB_DOWNLOAD_TIMEOUT": "120"})
    .uv_pip_install(
        "torch==2.8.0",
        "numpy==2.2.6",
        "transformers==4.57.1",
        "accelerate==1.11.0",
        "sentencepiece",
        "protobuf",
    )
    .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
)


@app.function(
    image=img, volumes={root: vol}, gpu="H100", memory=32768, cpu=2, timeout=600
)
def run(pair, docs, stage=0):
    import torch as t, random, time, re, glob, math
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM

    start = time.time()
    t.set_grad_enabled(False)
    t.manual_seed(123)
    t.backends.cuda.matmul.allow_tf32 = True
    repos = [
        "Qwen/Qwen2.5-1.5B-Instruct",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "utter-project/EuroLLM-1.7B",
        "Qwen/Qwen2.5-7B",
        "Qwen/Qwen3-1.7B-Base",
    ]
    models = []
    toks = []
    voc = []
    paths = []
    for i in pair:
        p = glob.glob(
            root
            + "/huggingface/hub/models--"
            + repos[i].replace("/", "--")
            + "/snapshots/*/config.json"
        )[0][:-11]
        paths.append(p)
        tok = AutoTokenizer.from_pretrained(p)
        toks.append(tok)
        voc.append(
            {
                " " + w[1:]: j
                for w, j in tok.get_vocab().items()
                if re.fullmatch("[Ġ▁][a-z]{3,12}", w)
            }
        )
        models.append(
            AutoModelForCausalLM.from_pretrained(
                p, dtype=t.bfloat16, attn_implementation="eager"
            )
            .cuda()
            .eval()
        )
    words = sorted(set(voc[0]) & set(voc[1]))
    random.Random(79).shuffle(words)
    assert len(words) > 768
    print(paths, len(words), flush=True)

    def norm(x):
        return F.normalize(x - x.mean(-2, keepdim=True), dim=-1)

    matches, docs = docs
    D, R = models
    ids = t.tensor(
        toks[1](
            docs, truncation=True, max_length=65, add_special_tokens=False
        ).input_ids,
        device="cuda",
    )

    def loss():
        x = R.model(ids[:, :-1], use_cache=False).last_hidden_state.flatten(0, 1)
        return t.cat(
            [
                F.cross_entropy(R.lm_head(a).float(), b, reduction="none")
                for a, b in zip(x.split(512), ids[:, 1:].reshape(-1).split(512))
            ]
        ).view(-1, 64)

    def weights(m, pos):
        i, j = pos
        h = m.config.num_attention_heads
        k = m.config.num_key_value_heads
        l = m.model.layers[i]
        a = l.self_attn
        v = (
            a.v_proj.weight.view(k, -1, m.config.hidden_size)[j * k // h].float().T
            * l.input_layernorm.weight.float()[:, None]
        )
        o = a.o_proj.weight.T.reshape(h, -1, m.config.hidden_size)[j].float()
        return v, o

    def ortho(x, y):
        a, _, b = t.linalg.svd(x.T @ y, full_matrices=False)
        return a @ b

    def coords(m, v):
        ix = [v[w] for w in words[768:8768]]
        return norm(m.model.embed_tokens.weight[ix].float()), norm(
            m.lm_head.weight[ix].float()
        )

    (ed, ud), (er, ur) = [coords(*x) for x in zip(models, voc)]
    A = ortho(er, ed)
    B = ortho(ud, ur)
    P = ortho(er, ed[t.randperm(len(er))])

    def ridge(x, y):
        gram = x.T @ x
        return t.linalg.solve(
            gram + t.eye(gram.size(0), device="cuda") * gram.diag().mean(), x.T @ y
        )

    C = ridge(er, ed)
    G = ridge(ur, ud).T
    base = loss()
    rows = []
    for idx, (d, r, _) in enumerate(matches[:20]):
        i, j = r
        l = R.model.layers[i]
        a = l.self_attn
        h = R.config.num_attention_heads
        v, o = weights(R, r)
        ix = {}

        def pre(_, args):
            x = args[0].float()
            ix["x"] = x * x.square().mean(-1, True).clamp_min(1e-10).rsqrt()

        def getz(_, args):
            ix["z"] = args[0].unflatten(-1, (h, -1))[:, :, j].float() @ o

        def change(_, args, res):
            y, p = res
            z = ix["z"]
            if mode == "zero":
                new = 0
            else:
                new = (p[:, j].float() @ (ix["x"] @ g)) @ f
            return ((y.float() - z + new).to(y.dtype), p)

        hooks = [
            l.input_layernorm.register_forward_pre_hook(pre),
            a.o_proj.register_forward_pre_hook(getz),
            a.register_forward_hook(change),
        ]
        u, w = weights(D, d)
        other = weights(
            D,
            [
                d[0],
                (d[1] + D.config.num_attention_heads // 2)
                % D.config.num_attention_heads,
            ],
        )
        row = dict(d=d, r=r)
        for mode, g, f in [
            ("zero", v, o),
            ("orth", A @ u, w @ B),
            ("ridge", C @ u, w @ G),
            ("other", C @ other[0], other[1] @ G),
            ("flipped", C @ u, w.flip(0) @ G),
            ("shuffled", P @ u, w @ P.T),
            ("self", v, o),
        ]:
            old = f * ((v @ o).norm() / (g @ f).norm())
            for gain in [0] if mode == "zero" else [0.05, 0.15, 0.35, -0.15]:
                f = old * gain
                diff = loss() - base
                row[mode + str(gain)] = diff.mean(1).tolist()
        for hook in hooks:
            hook.remove()
        rows.append(row)
    return dict(rows=rows, paths=paths, pair=pair, time=time.time() - start)


@app.local_entrypoint()
def main(pairs: str = "01,10,14,41", split: int = 2):
    docs = json.loads(Path("text.json").read_text())[48 * split : 48 * (split + 1)]

    def load(p):
        m = json.loads(Path("0" + "".join(sorted(p)) + ".json").read_text())["matches"][
            "ov"
        ]
        if p[0] > p[1]:
            m = [[b, a, c] for a, b, c in m]
        return list(map(int, p)), (m, docs)

    for r in run.starmap([load(p) for p in pairs.split(",")], order_outputs=False):
        Path(
            "gain" + "".join(map(str, r["pair"])) + "_" + str(split) + ".json"
        ).write_text(json.dumps(r))
        print("done", r["pair"], r["time"])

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

    def features(m, v):
        E = m.model.embed_tokens.weight[[v[w] for w in words]].float()
        U = m.lm_head.weight[[v[w] for w in words]].float()
        H = m.config.num_attention_heads
        K = m.config.num_key_value_heads
        feats = []
        names = []
        for i, l in enumerate(m.model.layers):
            a = l.self_attn

            def split(W, h):
                return W.reshape(h, -1, E.size(1)).repeat_interleave(H // h, 0).float()

            q, k, y, o = [
                split(w, h)
                for w, h in [
                    (a.q_proj.weight, H),
                    (a.k_proj.weight, K),
                    (a.v_proj.weight, K),
                    (a.o_proj.weight.T, H),
                ]
            ]
            names.extend([[i, j] for j in range(H)])
            blocks = []
            for s in [0, 384]:
                x = norm(E[s : s + 384]) * l.input_layernorm.weight
                u = norm(U[s : s + 384])
                for b, c, z in [(q, k, x), (y, o, u)]:
                    mat = (x @ b.mT) @ (c @ z.T)
                    mat = mat - mat.mean(-1, True)
                    mat = mat - mat.mean(-2, True)
                    mat.diagonal(dim1=-2, dim2=-1).zero_()
                    blocks.append(F.normalize(mat.flatten(1)).half())
            feats.append(t.stack(blocks))
        return names, t.cat(feats, 1)

    (an, A), (bn, B) = [features(*x) for x in zip(models, voc)]
    sim = (A @ B.mT).float()
    out = dict(pair=pair, paths=paths, n=len(words), matches={})
    for name, s in [("qk", sim[0]), ("ov", sim[1]), ("both", sim[:2].mean(0))]:
        pairs = []
        for n in s.flatten().argsort(descending=True)[:1000].tolist():
            i, j = divmod(n, len(bn))
            if any(a == an[i] or b == bn[j] for a, b, *_ in pairs):
                continue
            pairs.append([an[i], bn[j], sim[:, i, j].tolist()])
            if len(pairs) == 40:
                break
        out["matches"][name] = pairs
    print(out["matches"]["ov"][:2], flush=True)
    # STAGE
    out["time"] = time.time() - start
    return out


@app.local_entrypoint()
def main(pairs: str = "01,02,12", stage: int = 0):
    docs = json.loads(Path("../blind/review/eval_text.json").read_text())
    for r in run.map(
        [list(map(int, p)) for p in pairs.split(",")],
        kwargs=dict(docs=docs, stage=stage),
        order_outputs=False,
    ):
        Path(str(stage) + "".join(map(str, r["pair"])) + ".json").write_text(
            json.dumps(r)
        )
        print("done", r["pair"], r["time"])

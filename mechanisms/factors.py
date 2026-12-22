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
        "microsoft/phi-2",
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

    import numpy as np, io

    def features(m, v):
        ids = [v[w] for w in words[:768]]
        E = norm(m.model.embed_tokens.weight[ids].float())
        U, T = [norm(z.float()) for z in m.lm_head.weight[ids].chunk(2)]
        E = norm(m.model.embed_tokens.weight[ids[:384]].float())
        H = m.config.num_attention_heads
        K = m.config.num_key_value_heads

        def flat(mat):
            mat = mat - mat.mean(-1, True)
            mat = mat - mat.mean(-2, True)
            mat.diagonal(dim1=-2, dim2=-1).zero_()
            return F.normalize(mat.flatten(-2), dim=-1)

        gram = flat(U @ U.T)
        features = []
        stats = []
        for i, l in enumerate(m.model.layers):
            a = l.self_attn

            def split(W, h):
                return W.reshape(h, -1, E.size(1)).repeat_interleave(H // h, 0).float()

            y = split(a.v_proj.weight, K) * l.input_layernorm.weight.float()
            o = split((a.dense if hasattr(a, "dense") else a.o_proj).weight.T, H)
            z = (U @ y.mT) @ (o @ U.T)
            b = flat(z)
            residual = F.normalize(b - (b @ gram)[:, None] * gram)
            diag = z.diagonal(dim1=-2, dim2=-1)
            stat = t.stack(
                [
                    diag.mean(-1) / z.flatten(1).std(-1),
                    b @ gram,
                    z.flatten(1).norm(dim=1).log(),
                    (y.mT @ o).flatten(1).norm(dim=1).log(),
                ],
                1,
            )
            uy = U @ y.mT
            uo = U @ o.mT
            features.append(
                t.stack(
                    [
                        flat(uy @ uy.mT),
                        flat(uo @ uo.mT),
                        flat(uy @ uo.roll(H // 2, 0).mT),
                        flat((U @ split(a.v_proj.weight, K).mT) @ uo.mT),
                        flat((uy @ uo.mT) + (uo @ uy.mT)),
                        flat((uy @ uo.mT) - (uo @ uy.mT)),
                    ]
                ).half()
            )
            stats.append(stat)
        return t.cat(features, 1), t.cat(stats)

    (A, x), (B, y) = [features(*z) for z in zip(models, voc)]
    S = (A @ B.mT).float()
    p = t.randperm(384)
    sh = A[0] @ B[0].view(len(y), 384, 384)[:, p][:, :, p].flatten(1).T
    f = io.BytesIO()
    np.savez_compressed(
        f,
        S=S.cpu().numpy(),
        x=x.cpu().numpy(),
        y=y.cpu().numpy(),
        sh=sh.cpu().numpy(),
        paths=paths,
        time=time.time() - start,
    )
    return pair, f.getvalue()


@app.local_entrypoint()
def main(pairs: str = "01,02,04,12,14,24,03,13,23,34,05,15,25,35,45"):
    for p, f in run.map(
        [list(map(int, p)) for p in pairs.split(",")],
        kwargs=dict(docs=[]),
        order_outputs=False,
    ):
        Path("factors" + "".join(map(str, p)) + ".npz").write_bytes(f)
        print("done", p)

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
                tok.decode([j]): j
                for j in tok.get_vocab().values()
                if re.fullmatch(" [a-z]{3,12}", tok.decode([j]))
            }
        )
        models.append(
            AutoModelForCausalLM.from_pretrained(
                p, dtype=t.bfloat16, attn_implementation="sdpa"
            )
            .cuda()
            .eval()
        )
    import io, numpy as np

    tok = toks[0]
    m = models[0]
    H = m.config.num_attention_heads
    enc = tok(
        docs[:48],
        add_special_tokens=False,
        truncation=True,
        max_length=65,
        return_offsets_mapping=True,
    )
    ids = t.tensor(enc.input_ids, device="cuda")
    offs = np.array(
        tok(
            docs[48:],
            add_special_tokens=False,
            truncation=True,
            max_length=65,
            return_offsets_mapping=True,
        ).offset_mapping
    )[:, 1:]

    def nll():
        x = m.model(ids[:, :-1], use_cache=False).last_hidden_state.flatten(0, 1)
        return t.cat(
            [
                F.cross_entropy(m.lm_head(a).float(), b, reduction="none")
                for a, b in zip(x.split(512), ids[:, 1:].reshape(-1).split(512))
            ]
        )

    refs = {}

    def remember(i):
        def save(_, args):
            refs[i] = args[0].float().mean((0, 1)).reshape(H, -1)

        return save

    hooks = [
        (
            l.self_attn.dense if pair[0] == 5 else l.self_attn.o_proj
        ).register_forward_pre_hook(remember(i))
        for i, l in enumerate(m.model.layers)
    ]
    nll()
    for hook in hooks:
        hook.remove()
    ids = t.tensor(
        tok(
            docs[48:], truncation=True, add_special_tokens=False, max_length=65
        ).input_ids,
        device="cuda",
    )
    base = nll()
    effects = []
    for i, l in enumerate(m.model.layers):
        for j in range(H):

            def ablate(_, inp):
                x = inp[0].clone()
                x.unflatten(-1, (H, -1))[:, :, j, :] = refs[i][j]
                return (x,)

            h = (
                l.self_attn.dense if pair[0] == 5 else l.self_attn.o_proj
            ).register_forward_pre_hook(ablate)
            effects.append(nll() - base)
            h.remove()
        if i % 5 == 0:
            print(pair, i, time.time() - start, flush=True)
    f = io.BytesIO()
    np.savez_compressed(
        f,
        delta=t.stack(effects).cpu().numpy(),
        offs=offs,
        base=base.cpu().numpy(),
        H=H,
        path=paths[0],
        time=time.time() - start,
    )
    return pair[0], f.getvalue()


@app.local_entrypoint()
def main(indices: str = "012345", split: int = 8):
    docs = (
        json.loads(Path("sh.json").read_text())
        if split == 99
        else json.loads(Path("text.json").read_text())[
            48 * (split - 1) : 48 * (split + 1)
        ]
    )
    for i, f in run.map(
        [[int(j)] for j in indices], kwargs=dict(docs=docs), order_outputs=False
    ):
        Path(f"effects{i}_{split}.npz").write_bytes(f)
        print("done", i)

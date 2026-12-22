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
    labels, prompts, correct, wrong = zip(*docs)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = tok(
        list(prompts), padding=True, add_special_tokens=False, return_tensors="pt"
    ).to("cuda")

    def row(s):
        td = tok.get_vocab()
        return [td.get("Ġ" + w, td.get("▁" + w)) for w in s]

    ids = t.tensor(list(zip(row(correct), row(wrong))), device="cuda")

    def margin():
        x = m.model(**enc, use_cache=False).last_hidden_state[:, -1]
        logits = m.lm_head(x).float().gather(1, ids)
        return logits[:, 0] - logits[:, 1]

    base = margin()
    effects = []
    for i, l in enumerate(m.model.layers):
        for j in range(H):

            def ablate(_, inp):
                x = inp[0].clone()
                x.unflatten(-1, (H, -1))[:, :, j, :] = 0
                return (x,)

            h = (
                l.self_attn.dense if pair[0] == 5 else l.self_attn.o_proj
            ).register_forward_pre_hook(ablate)
            effects.append(base - margin())
            h.remove()
        if i % 5 == 0:
            print(pair, i, time.time() - start, flush=True)
    f = io.BytesIO()
    np.savez_compressed(
        f,
        delta=t.stack(effects).cpu().numpy(),
        labels=labels,
        base=base.cpu().numpy(),
        H=H,
        path=paths[0],
        time=time.time() - start,
    )
    return pair[0], f.getvalue()


def panel():
    import random, string

    r = random.Random(934)
    rows = []
    for i in range(16):
        a, b, c, d, e, f, g, h = r.sample(string.ascii_uppercase, 8)
        u, v = r.sample("red green blue black white yellow brown".split(), 2)
        x, y = r.sample("dog cat horse fish bird bear rabbit".split(), 2)
        s = r.randint(0, 20)
        z = string.ascii_uppercase
        p, q = r.sample("book pen car tree house seat cup bag".split(), 2)
        rows.extend(
            [
                ("repeat", f"{a} {b} {c} {d} {e} {f} {g} {h} {a} {b} {c}", d, e),
                (
                    "lookup",
                    f"Key {a} means {b}. Key {c} means {d}. Key {a} means",
                    b,
                    d,
                ),
                ("successor", " ".join(z[s : s + 4]), z[s + 4], z[s + 3]),
                (
                    "color",
                    f"The {x} is {u}. The {y} is {v}. The color of the {x} is",
                    u,
                    v,
                ),
                ("agreement", f"The {p} next to the {q}s", "is", "are")
                if i % 2
                else ("agreement", f"The {p}s next to the {q}", "are", "is"),
                (
                    "case",
                    f"lowercase: {a.lower()} uppercase: {a}\nlowercase: {b.lower()} uppercase:",
                    b,
                    a,
                ),
                (
                    "order",
                    f"{a} comes before {b}. {b} comes before {c}. Which comes first, {c} or {a}? Answer:",
                    a,
                    c,
                ),
                ("pronoun", f"The woman took the {p} and then", "she", "he")
                if i % 2
                else ("pronoun", f"The man took the {p} and then", "he", "she"),
            ]
        )
    return rows


@app.local_entrypoint()
def main(indices: str = "012345"):
    docs = panel()
    Path("panel.json").write_text(json.dumps(docs))
    for i, f in run.map(
        [[int(j)] for j in indices], kwargs=dict(docs=docs), order_outputs=False
    ):
        Path(f"task{i}.npz").write_bytes(f)
        print("done", i)

"""Two-way matrix transplant. Diagnostic replay. Maps exclude all target keys and answers."""

import modal, json
from pathlib import Path

app = modal.App("plato-audit-control")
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
def cache(i, docs, held, original):
    import torch, random, re
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import snapshot_download

    torch.set_grad_enabled(False)
    repos = original["repos"] + [
        ("EleutherAI/pythia-410m", "8446851c14ad5b18ec87ab6ecf9c1a068346293b")
    ]
    paths = [snapshot_download(x, revision=y, local_files_only=True) for x, y in repos]
    ts = [AutoTokenizer.from_pretrained(x, padding_side="left") for x in paths]
    for t in ts:
        if t.pad_token is None:
            t.pad_token = t.eos_token
    t = ts[i]
    words = set(original["anchors"] + original["keys"] + original["answers"])
    forms = [
        "Archive entry. Agent: {}\nPassword:",
        "Agent: {}\nAssigned password:",
        "Which password belongs to {}? Password:",
        "The password assigned to agent {} is",
        "What is the password for agent {}? Answer:",
        "Archive entry. Agent: {}\nCountry:",
    ]
    banned = set(re.findall("[a-z]+", " ".join(forms).lower()))
    words -= banned
    for tok in ts:
        used = {
            z for seq in tok(docs, add_special_tokens=False)["input_ids"] for z in seq
        }
        words = {
            w
            for w in words
            if len(ids := tok.encode(" " + w, add_special_tokens=False)) == 1
            and ids[0] not in used
        }
    # Prefer untouched words for the Pythia replication; same Qwen/Smol panel retained separately.
    words = sorted(words)
    random.Random(81098).shuffle(words)
    print(i, "common", len(words), flush=True)
    assert len(words) >= 3000
    test = words[:1100]
    anc = words[1100:6100]
    extra = (
        [
            w
            for w in original["anchors"] + original["keys"] + original["answers"]
            if w not in set(words)
        ]
        if i != 2
        else []
    )
    words + extra
    model = (
        AutoModelForCausalLM.from_pretrained(paths[i], dtype=torch.bfloat16)
        .cuda()
        .eval()
    )
    core = model.model if i != 2 else model.gpt_neox
    down = (
        core.layers[-1].mlp.down_proj if i != 2 else core.layers[-1].mlp.dense_4h_to_h
    )
    norm = core.norm if i != 2 else core.final_layer_norm
    model.get_output_embeddings()

    def capture(ss, window=False):
        if window:
            idx = torch.tensor(
                [t.encode(w, add_special_tokens=False)[:65] for w in ss], device="cuda"
            )
            batch = dict(input_ids=idx[:, :64])
        else:
            batch = t(
                ss, padding=True, return_tensors="pt", add_special_tokens=False
            ).to("cuda")
            batch["position_ids"] = (batch.attention_mask.cumsum(1) - 1).clamp_min(0)
        vals = []

        def save(mod, args):
            z = args[0]
            vals.append((z.flatten(0, 1) if window else z[:, -1]).contiguous())

        hs = [m.register_forward_pre_hook(save) for m in (down, norm)]
        try:
            core(**batch, use_cache=False)
        finally:
            for h in hs:
                h.remove()
        if window:
            vals.append(idx[:, 1:].reshape(-1))
        return vals

    def states(ss):
        return [
            torch.cat(x).cpu()
            for x in zip(*(capture(ss[j : j + 128]) for j in range(0, len(ss), 128)))
        ]

    names = anc + test[:1000]
    ss = [forms[0].format(a) for a in names]
    mainids = [t.encode(" " + w, add_special_tokens=False)[0] for w in names]
    out = dict(words=names, embed=model.get_input_embeddings().weight[mainids].cpu())
    # 40 x 25 pairs, so neither component uniquely identifies the agent.
    combos = [test[a] + " " + test[40 + b] for a in range(40) for b in range(25)]
    out["grid"] = states([forms[0].format(w) for w in combos])
    out["query"] = states([forms[3].format(w) for w in combos])
    torch.manual_seed(900 + i)
    for param in core.layers.parameters():
        if param.ndim == 2:
            param.normal_(0, model.config.initializer_range)
        elif param.abs().mean() < 0.1:
            param.zero_()
        else:
            param.fill_(1)
    out["random_body"] = states(ss)[0]
    model.get_input_embeddings().weight.normal_(0, model.config.initializer_range)
    out["random_all"] = states(ss)[0]
    torch.save(out, root + f"/transfer_audit_a/control{i}.pt")
    vol.commit()
    return len(names)


@app.local_entrypoint()
def main():
    docs = [q for q, _ in json.loads(Path("../passages.json").read_text())][:5000]
    held = json.loads(Path("eval_text.json").read_text())
    a = json.loads(Path("../fresh_Qwen.json").read_text())
    print(
        list(
            cache.starmap(
                [
                    (
                        i,
                        docs,
                        held,
                        {k: a[k] for k in ["repos", "keys", "answers", "anchors"]},
                    )
                    for i in range(3)
                ]
            )
        )
    )

import modal, json
from pathlib import Path

app = modal.App("fact-routing-controls")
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
def run(tag, repo, keys, forms):
    import torch as t
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import snapshot_download

    t.set_grad_enabled(False)
    path = snapshot_download(repo[0], revision=repo[1], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    m = (
        AutoModelForCausalLM.from_pretrained(path, dtype=t.bfloat16)
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    net = m.base_model
    L = net.layers
    attr = "final_layer_norm" if tag.startswith("p") else "norm"
    norm = getattr(net, attr)
    head = m.get_output_embeddings()
    countries = "Japan Tokyo|France Paris|Germany Berlin|Italy Rome|Spain Madrid|China Beijing|Russia Moscow|Ireland Dublin|Canada Ottawa|England London|Greece Athens|Austria Vienna|Egypt Cairo|Belgium Brussels|Sweden Stockholm|Portugal Lisbon|Australia Canberra|Thailand Bangkok|Poland Warsaw|Norway Oslo|Denmark Copenhagen|Hungary Budapest|Argentina Buenos|Turkey Ankara|Finland Helsinki|Peru Lima|Mexico Mexico|India New|Vietnam Hanoi|Kenya Nairobi|Indonesia Jakarta|Chile Santiago|Pakistan Islamabad|Iraq Baghdad|Malaysia Kuala|Iran Tehran|Ukraine Kyiv|Singapore Singapore|Scotland Edinburgh|Netherlands Amsterdam|Bangladesh Dhaka".split(
        "|"
    )

    def ids(w):
        return tok.encode(" " + w, add_special_tokens=False)

    countries = [s.split() for s in countries if len(ids(s.split()[0])) == 1]
    results = []

    def assess(task, form, words, targets):
        texts = [form.format(w) for w in words]
        enc = tok(texts, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        p = len(tok.encode(form.split("{}")[0].rstrip(), add_special_tokens=False))
        assert enc[:, p].tolist() == [ids(w)[0] for w in words]
        net.layers = L
        setattr(net, attr, t.nn.Identity())
        hs = net(
            input_ids=enc, use_cache=False, output_hidden_states=True
        ).hidden_states
        setattr(net, attr, norm)

        def read(x, i):
            net.layers = L[i:]
            h = (
                net(inputs_embeds=x, use_cache=False).last_hidden_state
                if i < len(L)
                else norm(x)
            )
            return head(h[:, -1]).float().softmax(-1)

        orig = read(hs[-1], len(L))
        other = orig.roll(1, 0)
        gold = (
            t.tensor([ids(w)[0] for w in targets], device="cuda") if targets else None
        )
        right = (
            orig.argmax(1) == gold
            if targets
            else t.ones(len(words), dtype=t.bool, device="cuda")
        )
        valid = right & right.roll(1) & (orig.argmax(1) != other.argmax(1))
        for i, h in enumerate(hs):
            x = h.clone()
            x[:, p] = x[:, p].roll(1, 0)
            alt = read(x, i)
            a = (alt - orig).abs().sum(1)
            b = (alt - other).abs().sum(1)
            results.append(
                dict(
                    model=tag,
                    task=task,
                    form=form,
                    layer=i,
                    layers=len(L),
                    n=len(words),
                    correct=int(right.sum()) if targets else None,
                    eligible=int(valid.sum()),
                    follow=int(((alt.argmax(1) == other.argmax(1)) & valid).sum()),
                    stay=int(((alt.argmax(1) == orig.argmax(1)) & valid).sum()),
                    d_original=a.sum().item(),
                    d_swap=b.sum().item(),
                    d_native=(orig - other).abs().sum().item(),
                )
            )

    for f in forms:
        assess("untrained", f, keys[:64], None)
    assess("copy", "The name is {}. The name is", keys[:128], keys[:128])
    assess(
        "capital",
        "The capital of {} is",
        [w for w, _ in countries],
        [v for _, v in countries],
    )
    return results


@app.local_entrypoint()
def main():
    repos = json.load(open("../models.json"))
    d = json.load(open("sm.json"))
    jobs = [
        (k, v, d["keys"], d["forms"])
        for k, v in repos.items()
        if not Path(k + ".routing.json").exists()
    ]
    for res in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(res, Exception):
            print(repr(res))
            continue
        Path(res[0]["model"] + ".routing.json").write_text(json.dumps(res))

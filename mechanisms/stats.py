from test import *

d = json.load(open("score.json"))
for mode in ["5", "99", "different", "phi"]:
    sets = [
        v
        for k, v in d.items()
        if k.startswith(mode + "-")
        or (
            k.startswith("5-")
            and (
                (mode == "different" and k[-2:] not in ("03", "04", "34"))
                or (mode == "phi" and "5" in k[-2:])
            )
        )
    ]
    print(mode, len(sets))
    for key in [
        "matched",
        "layer",
        "layer_null",
        "global_hit",
        "global_null",
        "gram_removed",
        "heldout",
        "input_output",
        "broken",
        "permuted",
        "opposite",
        "copy",
        "gram",
        "magnitude",
        "weightnorm",
        "depth",
        "robust",
        "novelwords",
        "vocab",
        "across_all",
        "tail",
        "n",
        "nnovel",
    ]:
        if mode != "5" and key not in ("matched", "global_hit", "layer", "opposite"):
            continue
        print(key, np.round(np.mean([z[key] for z in sets], 0), 5))
    print("max p", max(z["p"] for z in sets), "min ci", min(z["ci"][0] for z in sets))

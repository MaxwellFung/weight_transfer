"""Reproduce synthetic country profiles and evaluate them with the midpoint graft."""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMS = [
    "What is the capital of {}?",
    "What language is spoken in {}?",
    "What is the capital of {}, and what language is spoken there?",
]


def profiles(seed):
    rows = json.loads((HERE.parent / "inputs/source.json").read_text())
    rng = random.Random(seed)
    names = [
        a + b for a in ["Vel", "Nor", "Sor", "Bel", "Mar", "Cor", "Lor", "Tal"]
        for b in ["avia", "essa", "oria", "enna"]
    ]
    names = rng.sample(names, 8)
    cities = rng.sample(sorted({city for _, city, _ in rows}), len(names))
    languages = rng.sample(sorted({lang for _, _, lang in rows}), len(names))
    records = []
    for name, city, lang in zip(names, cities, languages):
        answers = [city, lang, f"The capital of {name} is {city}. The language spoken there is {lang}."]
        for form, answer in zip(FORMS, answers):
            records.append(dict(subject=name, prompt=form.format(name), answer=answer))
    return records


if __name__ == "__main__":
    print(json.dumps(profiles(42), ensure_ascii=False, indent=2))


def large_profiles(seed):
    """Balance each answer pool across 500 distinct fictional countries."""
    rows = json.loads((HERE.parent / "inputs/source.json").read_text())
    rng = random.Random(seed)
    names = [a + b + c
             for a in ("Vel", "Nor", "Sor", "Bel", "Mar", "Cor", "Lor", "Tal", "Kel", "Zor")
             for b in ("an", "el", "ir", "ol", "ur", "av", "em", "in", "or", "un")
             for c in ("ia", "essa", "ora", "enna", "ara")]
    assert len(set(names)) == 500

    def assign(values):
        pool = sorted(set(values))
        labels = []
        while len(labels) < len(names):
            labels.extend(rng.sample(pool, len(pool)))
        labels = labels[:len(names)]
        rng.shuffle(labels)
        return labels

    cities = assign(city for _, city, _ in rows)
    languages = assign(lang for _, _, lang in rows)
    records = []
    for name, city, lang in zip(names, cities, languages):
        answers = [city, lang, f"The capital of {name} is {city}. The language spoken there is {lang}."]
        for form, answer in zip(FORMS, answers):
            records.append(dict(subject=name, prompt=form.format(name), answer=answer))
    return records


ATTRIBUTES = [
    ("capital", "seat of government"),
    ("largest city", "most populous city"),
    ("oldest city", "earliest founded city"),
    ("main port", "principal harbor"),
    ("financial center", "center of banking"),
    ("university town", "town known for higher education"),
    ("former capital", "previous seat of government"),
    ("rail hub", "main railway junction"),
]
FIT_FRAMES = ["What is the {attr} of {subject}?", "For {subject}, name its {attr}."]


def attribute_profiles(seed=71027):
    rng = random.Random(seed)
    pool = sorted({city for _, city, _ in json.loads((HERE.parent / "inputs/source.json").read_text())})
    names = rng.sample(sorted({row["subject"] for row in large_profiles(42)}), 128)
    rows = []
    for start in range(0, len(names), 2):
        cities = rng.sample(pool, 16)
        for k, name in enumerate(names[start:start+2]):
            for j, (attr, alias) in enumerate(ATTRIBUTES):
                distractor = ATTRIBUTES[j ^ 1][0]
                forms = [f.format(subject=name, attr=attr) for f in FIT_FRAMES]
                forms += [f"Which city serves as the {attr} in {name}?",
                          f"In {name}, which city is its {alias}?",
                          f"For {name}, name its {attr} rather than its {distractor}."]
                for form_id, prompt in enumerate(forms):
                    rows.append(dict(subject=name, attribute=attr, form=form_id,
                                     prompt=prompt, answer=cities[8*k+j]))
    return rows

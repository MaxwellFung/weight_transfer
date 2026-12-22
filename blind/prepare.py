import json, random, hashlib
import pyarrow.parquet as pq
from pathlib import Path

data = Path("/tmp/calwiki.parquet")
print(hashlib.sha256(data.read_bytes()).hexdigest())
rng = random.Random(7208)
pool = []
for line in pq.read_table(data)["text"].to_pylist():
    w = line.split()
    if len(w) < 23 or w[0] == "=":
        continue
    end = rng.randint(10, 21)
    pool.append((" ".join(w[:end]), " " + w[end]))
rng.shuffle(pool)
assert len(dict(pool)) >= 5512
Path(__file__).with_name("passages.json").write_text(
    json.dumps(list(dict(pool).items())[:5512])
)

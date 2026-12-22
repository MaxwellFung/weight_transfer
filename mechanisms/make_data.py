# uv run --with pyarrow python make_data.py
import pyarrow.parquet as pq, json, urllib.request, io


def get(url):
    return urllib.request.urlopen(url).read()


wiki = get(
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
)
docs = [
    x.strip()
    for x in pq.read_table(io.BytesIO(wiki))["text"].to_pylist()
    if len(x) > 400
]
json.dump(docs, open("text.json", "w"))
sh = get(
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
).decode()
json.dump(
    [
        sh[sh.index("\n", i) + 1 : sh.index("\n", i) + 701]
        for i in range(0, 1100000, 23000)
    ],
    open("sh.json", "w"),
)

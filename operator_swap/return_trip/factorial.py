import csv

s = list(csv.DictReader(open("cross/scores.csv")))
for leg in ["output", "both"]:
    for m in ["informed", "other"]:
        for block in ["", "_forwardblock", "_untrained"]:
            print(
                leg,
                m,
                block or "reverse",
                *[
                    sum(
                        int(r["digits"])
                        for r in s
                        if r["method"] == m
                        and r["leg"] == leg + block
                        and r["task"] == task
                    )
                    for task in ["reverse", "forward"]
                ],
            )

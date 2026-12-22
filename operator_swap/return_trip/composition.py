import json, csv
from pathlib import Path

rows = []
for path in sorted(Path(".").glob("*.json")):
    d = json.loads(path.read_text())
    for direction, tasks in d["scores"].items():

        def good(k):
            return {i for i, row in enumerate(tasks["reverse"][k]) if all(row[:-1])}

        a = good("template_input")
        b = good("informed_output")
        c = good("informed_both")
        u = good("informed_both_untrained")
        rows.append(
            dict(
                file=path.name,
                donor_to_recipient=direction,
                enter=len(a),
                exit_frozen=len(good("template_output")),
                exit_refit=len(b),
                both_refit=len(c),
                both_refit_untrained=len(u),
                separate_success=len(a & b),
                joint_success=len(a & b & c),
            )
        )
with open("composition.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print({k: sum(r[k] for r in rows) for k in list(rows[0])[2:]})

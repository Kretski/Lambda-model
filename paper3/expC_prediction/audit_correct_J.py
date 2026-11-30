import csv
import json
from pathlib import Path
from collections import defaultdict

folder = Path(__file__).resolve().parent / "audit_m21_q4_radial_profiles"
src = folder / "radial_profiles.csv"

groups = defaultdict(list)

with open(src, newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        groups[int(row["N"])].append(row)

results = []

for N, rows in sorted(groups.items()):
    rows.sort(key=lambda x: int(x["i"]))

    p = [
        complex(float(x["p_real"]), float(x["p_imag"]))
        for x in rows
    ]

    r = [float(x["r"]) for x in rows]
    p_scale = max(abs(x) for x in p)

    # Изключваме началния възел и първия интервал.
    candidates = [
        (abs(p[i + 1] - p[i]) / p_scale, i, i + 1)
        for i in range(1, len(p) - 1)
    ]

    j_max, i_left, i_right = max(candidates)

    results.append({
        "N": N,
        "max_abs_p": p_scale,
        "J_max_normalized": j_max,
        "left_index": i_left,
        "right_index": i_right,
        "left_r": r[i_left],
        "right_r": r[i_right],
        "delta_p_abs": abs(p[i_right] - p[i_left]),
        "p_left_abs": abs(p[i_left]),
        "p_right_abs": abs(p[i_right]),
    })

out = folder / "corrected_J_summary.json"
out.write_text(json.dumps(results, indent=2), encoding="utf-8")

print(json.dumps(results, indent=2))
print("\nSaved:", out)

import csv
import json
from pathlib import Path

folder = (
    Path(__file__).resolve().parent
    / "audit_m21_q4_radial_profiles"
)

src = folder / "radial_profiles.csv"
groups = {}

with open(src, newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        N = int(row["N"])
        groups.setdefault(N, []).append(row)

results = []

for N, rows in sorted(groups.items()):
    rows.sort(key=lambda x: int(x["i"]))

    first = rows[0]
    second = rows[1]
    third = rows[2]

    def p(row):
        return complex(
            float(row["p_real"]),
            float(row["p_imag"])
        )

    p0, p1, p2 = p(first), p(second), p(third)

    results.append({
        "N": N,
        "r0": float(first["r"]),
        "r1": float(second["r"]),
        "r2": float(third["r"]),
        "p0_abs": abs(p0),
        "p1_real": p1.real,
        "p1_imag": p1.imag,
        "p1_abs": abs(p1),
        "p2_abs": abs(p2),
        "first_step_delta_p": abs(p1-p0),
        "first_step_delta_p_over_max": (
            abs(p1-p0)
            / max(abs(p(combined)) for combined in rows)
        ),
        "H0_abs": float(first["H_abs"]),
        "H1_abs": float(second["H_abs"]),
        "H2_abs": float(third["H_abs"]),
    })

out = folder / "initial_endpoint_audit.json"
out.write_text(json.dumps(results, indent=2), encoding="utf-8")

print(json.dumps(results, indent=2))
print("\nSaved:", out)

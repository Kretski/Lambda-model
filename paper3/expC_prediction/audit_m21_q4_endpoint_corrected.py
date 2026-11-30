import sys
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stage5I_3_resonance_v2 as S

M = -21
F = complex(13.574754896642222, -0.04926797933843497)
OMEGA = 2.0 * np.pi * F

N_VALUES = [150, 300, 600, 1200]

OLD_ACTIONS = {
    150: complex(10.214998511563943, -0.2715986651861051),
    300: complex(10.220473612139546, -0.27317840102946045),
    600: complex(10.22320079564031, -0.27396461863976285),
    1200: complex(10.224561807429428, -0.27435681932215267),
}

OUT = HERE / "audit_m21_q4_endpoint_corrected"
OUT.mkdir(exist_ok=True)

r_sp, omega_lr = S.find_light_ring(M)
r_minus = complex(r_sp, 0.0)
r_B = float(S.R_B)

# Find the nonzero Hamiltonian root at the exact lower endpoint.
p_star = S.solve_p_complex(
    OMEGA,
    M,
    r_minus,
    p_initial=139.25896560211567 - 40.001782765909546j
)

if p_star is None:
    raise RuntimeError("Could not recover endpoint Hamiltonian root")

H_star = S.hamiltonian(OMEGA, p_star, M, r_minus)

if abs(H_star) > 1e-8:
    raise RuntimeError(f"Endpoint root residual too large: {abs(H_star)}")


def run_corrected(n):
    r_path = np.linspace(r_minus, r_B, n)
    p_values = np.zeros(n, dtype=complex)

    # The key audit change: start on H=0, not at p=0.
    p_values[0] = p_star
    p_previous = p_star

    eps_p_probe = 1.0

    H_pp = (
        S.hamiltonian(OMEGA, eps_p_probe + 0j, M, r_minus)
        - 2.0 * S.hamiltonian(OMEGA, 0j, M, r_minus)
        + S.hamiltonian(OMEGA, -eps_p_probe + 0j, M, r_minus)
    ) / eps_p_probe**2

    H_r = S.compute_H_r_at_turning_point(
        OMEGA, M, r_minus
    )

    is_saddle = abs(H_r) < S.SADDLE_POINT_H_R_THRESHOLD

    if is_saddle:
        H_rr = S.compute_H_rr_at_turning_point(
            OMEGA, M, r_minus
        )

    fallback_count = 0
    branch_flip_count = 0

    for i, rr_complex in enumerate(r_path):
        rr = float(np.real(rr_complex))

        if i == 0:
            continue

        if i == 1:
            delta_r = rr - float(np.real(r_minus))

            if is_saddle:
                p_seed = delta_r * np.sqrt(-H_rr / H_pp)
            else:
                radicand = -2.0 * H_r * delta_r / H_pp
                p_seed = np.sqrt(radicand)
        else:
            p_seed = p_previous

        p_new = S.solve_p_complex(
            OMEGA, M, rr, p_initial=p_seed
        )

        if p_new is None and i == 1:
            fallback_count += 1
            p_new = S.solve_p_complex(
                OMEGA, M, rr, p_initial=-p_seed
            )

        if p_new is None:
            raise RuntimeError(
                f"Continuation failed at N={n}, i={i}, r={rr}"
            )

        if abs(p_new - p_previous) > abs(-p_new - p_previous):
            p_new = -p_new
            branch_flip_count += 1

        p_values[i] = p_new
        p_previous = p_new

    action = np.trapezoid(p_values, r_path)

    rows = []
    h_values = []

    for i, (rr, pp) in enumerate(zip(r_path, p_values)):
        r_real = float(np.real(rr))
        r_imag = float(np.imag(rr))
        H = S.hamiltonian(OMEGA, pp, M, r_real)
        h_values.append(abs(H))

        rows.append({
            "N": n,
            "i": i,
            "r_real": r_real,
            "r_imag": r_imag,
            "p_real": float(pp.real),
            "p_imag": float(pp.imag),
            "H_abs": float(abs(H)),
        })

    dr = float(np.real(r_path[1] - r_path[0]))
    endpoint_correction = 0.5 * dr * p_star

    summary = {
        "N": n,
        "action_real": float(action.real),
        "action_imag": float(action.imag),
        "old_action_real": float(OLD_ACTIONS[n].real),
        "old_action_imag": float(OLD_ACTIONS[n].imag),
        "action_difference_real": float(
            (action - OLD_ACTIONS[n]).real
        ),
        "action_difference_imag": float(
            (action - OLD_ACTIONS[n]).imag
        ),
        "predicted_endpoint_correction_real": float(
            endpoint_correction.real
        ),
        "predicted_endpoint_correction_imag": float(
            endpoint_correction.imag
        ),
        "endpoint_root_residual": float(abs(H_star)),
        "endpoint_H_abs": float(h_values[0]),
        "max_H_abs": float(max(h_values)),
        "fallback_count": fallback_count,
        "branch_flip_count": branch_flip_count,
        "max_abs_imag_r": float(
            max(abs(row["r_imag"]) for row in rows)
        ),
    }

    return rows, summary


all_rows = []
summaries = []

for n in N_VALUES:
    print(f"\nRunning corrected endpoint profile N={n}")
    rows, summary = run_corrected(n)
    all_rows.extend(rows)
    summaries.append(summary)
    print(json.dumps(summary, indent=2))

with open(OUT / "corrected_profiles.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
    writer.writeheader()
    writer.writerows(all_rows)

with open(OUT / "corrected_summary.json", "w", encoding="utf-8") as f:
    json.dump(summaries, f, indent=2)

metadata = {
    "m": M,
    "frequency_hz": [F.real, F.imag],
    "r_sp": float(np.real(r_sp)),
    "r_B": r_B,
    "p_star_real": float(p_star.real),
    "p_star_imag": float(p_star.imag),
    "H_p_star_abs": float(abs(H_star)),
    "method": (
        "Audit-only copy of production radial continuation. "
        "Only endpoint value changed from p(0)=0 to the "
        "nonzero Hamiltonian root p_star. Production solver untouched."
    ),
}

with open(OUT / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("\nAUDIT COMPLETE")
print("Output:", OUT)

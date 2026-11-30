import sys
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stage5I_3_resonance_v2 as S

M = -21
F = complex(13.574754896642222, -0.04926797933843497)
omega = 2.0 * np.pi * F

r_sp, omega_lr = S.find_light_ring(M)
r_minus = complex(r_sp, 0.0)
r_B = S.R_B

eps = 1.0

Hpp = (
    S.hamiltonian(omega, eps + 0j, M, r_minus)
    - 2.0 * S.hamiltonian(omega, 0j, M, r_minus)
    + S.hamiltonian(omega, -eps + 0j, M, r_minus)
) / eps**2

Hr = S.compute_H_r_at_turning_point(
    omega, M, r_minus
)

Hrr = S.compute_H_rr_at_turning_point(
    omega, M, r_minus
)

threshold = S.SADDLE_POINT_H_R_THRESHOLD
is_saddle = abs(Hr) < threshold

Z_turn = -2.0 * Hr / Hpp
Z_saddle = -Hrr / Hpp

rows = []

for N in [150, 300, 600, 1200]:
    r_path = np.linspace(r_minus, r_B, N)
    delta_r = r_path[1] - r_minus

    if is_saddle:
        p_seed = delta_r * np.sqrt(Z_saddle)
        seed_type = "saddle"
    else:
        p_seed = np.sqrt(Z_turn * delta_r)
        seed_type = "ordinary_turning_point"

    rows.append({
        "N": N,
        "seed_type": seed_type,
        "delta_r_real": float(np.real(delta_r)),
        "delta_r_imag": float(np.imag(delta_r)),
        "p_seed_real": float(np.real(p_seed)),
        "p_seed_imag": float(np.imag(p_seed)),
        "Z_used_real": float(np.real(Z_saddle if is_saddle else Z_turn)),
        "Z_used_imag": float(np.imag(Z_saddle if is_saddle else Z_turn)),
        "max_abs_imag_r": float(np.max(np.abs(np.imag(r_path)))),
    })

result = {
    "m": M,
    "frequency_hz": [F.real, F.imag],
    "r_sp": r_sp,
    "r_B": r_B,
    "H_r_real": float(np.real(Hr)),
    "H_r_imag": float(np.imag(Hr)),
    "abs_H_r": float(abs(Hr)),
    "saddle_threshold": float(threshold),
    "is_saddle_point_case": bool(is_saddle),
    "H_pp_real": float(np.real(Hpp)),
    "H_pp_imag": float(np.imag(Hpp)),
    "H_rr_real": float(np.real(Hrr)),
    "H_rr_imag": float(np.imag(Hrr)),
    "Z_turn_real": float(np.real(Z_turn)),
    "Z_turn_imag": float(np.imag(Z_turn)),
    "Z_saddle_real": float(np.real(Z_saddle)),
    "Z_saddle_imag": float(np.imag(Z_saddle)),
    "seeds": rows,
}

out = HERE / "audit_m21_q4_seed_branch.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")

print(json.dumps(result, indent=2))
print("\nSaved:", out)

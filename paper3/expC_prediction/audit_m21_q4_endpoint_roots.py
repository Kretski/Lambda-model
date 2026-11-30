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

# Approximate limiting p inferred from the four first nodes.
p_guesses = [
    complex(139.3927195974296, -39.81621169670781),
    complex(139.19636951795502, -40.01099817249995),
    complex(139.2069730337629, -40.07733365221208),
    complex(139.23980025931522, -40.10258754221835),
]

p_guess = sum(p_guesses) / len(p_guesses)

results = []

# Test both the observed nonzero branch and several alternatives.
initial_guesses = [
    p_guess,
    -p_guess,
    0.5 * p_guess,
    1.5 * p_guess,
    100.0 + 0.0j,
    150.0 - 50.0j,
]

for p0 in initial_guesses:
    p_root = S.solve_p_complex(
        omega,
        M,
        r_sp,
        p_initial=p0
    )

    if p_root is None:
        results.append({
            "initial_guess": [p0.real, p0.imag],
            "success": False
        })
        continue

    H = S.hamiltonian(omega, p_root, M, r_sp)

    results.append({
        "initial_guess": [p0.real, p0.imag],
        "success": True,
        "root_real": float(p_root.real),
        "root_imag": float(p_root.imag),
        "root_abs": float(abs(p_root)),
        "H_abs": float(abs(H)),
        "distance_from_p0": float(abs(p_root)),
        "distance_from_observed_limit": float(abs(p_root-p_guess)),
    })

output = {
    "m": M,
    "frequency_hz": [F.real, F.imag],
    "r_sp": float(r_sp),
    "p_observed_limit_estimate": [
        float(p_guess.real),
        float(p_guess.imag)
    ],
    "H_at_p_zero": float(abs(S.hamiltonian(
        omega, 0j, M, r_sp
    ))),
    "tests": results
}

out = HERE / "audit_m21_q4_endpoint_roots.json"
out.write_text(json.dumps(output, indent=2), encoding="utf-8")

print(json.dumps(output, indent=2))
print("\nSaved:", out)

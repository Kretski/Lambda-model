import sys
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stage5I_3_resonance_v2 as S

M = -21
F = complex(13.574754896642222, -0.04926797933843497)
OMEGA = 2.0 * np.pi * F

OLD_ACTIONS = {
    150: complex(10.214998511563943, -0.2715986651861051),
    300: complex(10.220473612139546, -0.27317840102946045),
    600: complex(10.22320079564031, -0.27396461863976285),
    1200: complex(10.224561807429428, -0.27435681932215267),
}

r_sp, omega_lr = S.find_light_ring(M)

results = []

for N, old_action in OLD_ACTIONS.items():
    production_action = S.radial_action_complex(
        OMEGA,
        M,
        complex(r_sp, 0.0),
        S.R_B,
        n=N
    )

    difference = production_action - old_action

    row = {
        "N": N,
        "production_real": float(production_action.real),
        "production_imag": float(production_action.imag),
        "profile_old_real": float(old_action.real),
        "profile_old_imag": float(old_action.imag),
        "difference_real": float(difference.real),
        "difference_imag": float(difference.imag),
        "difference_abs": float(abs(difference)),
        "match_1e_10": bool(abs(difference) < 1e-10),
    }

    results.append(row)
    print(json.dumps(row, indent=2))

out = HERE / "audit_m21_q4_production_comparison.json"
out.write_text(json.dumps(results, indent=2), encoding="utf-8")

print("\nSaved:", out)

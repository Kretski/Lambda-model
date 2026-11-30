import sys
import csv
import json
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stage5I_3_resonance_v2 as S

# ------------------------------------------------------------
# Frozen-root control: m=-21, q=4
# ------------------------------------------------------------

M = -21
F_ROOT = complex(
    13.574754896642222,
    -0.04926797933843497
)
OMEGA = 2.0 * np.pi * F_ROOT
N_VALUES = [150, 300, 600, 1200]

OUT = HERE / "audit_m21_q4_radial_profiles"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------
# Metadata helpers
# ------------------------------------------------------------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=HERE,
            text=True,
            stderr=subprocess.STDOUT
        ).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


# ------------------------------------------------------------
# Complex-safe Hamiltonian derivatives
# ------------------------------------------------------------

def Fprime_complex(k):
    t = np.tanh(S.H0 * k)

    return (
        (S.G_GRAV + 3.0 * S.GAMMA * k**2) * t
        + (S.G_GRAV * k + S.GAMMA * k**3)
        * S.H0 * (1.0 - t**2)
    )


def radial_velocity(omega, p, r):
    k = np.sqrt(p**2 + (M / r)**2)

    doppler = (
        M * S.C_METHODS / r**2
        + M * S.OMEGA
    )

    Fp = Fprime_complex(k)

    Hp = 0.5 * Fp * p / k
    Homega = -(omega - doppler)

    return -Hp / Homega


# ------------------------------------------------------------
# Instrument production radial_action_complex().
#
# We intercept solve_p_complex() calls, but do not replace
# the production continuation or branch-selection logic.
# ------------------------------------------------------------

def capture_profile(n):
    r_sp, omega_lr = S.find_light_ring(M)

    if r_sp is None:
        raise RuntimeError("Could not determine light ring")

    r_B = S.R_B

    original_solver = S.solve_p_complex
    original_radial = S.radial_action_complex

    calls = []

    def traced_solver(*args, **kwargs):
        omega = args[0] if len(args) > 0 else kwargs["omega"]
        m = args[1] if len(args) > 1 else kwargs["m"]
        r = args[2] if len(args) > 2 else kwargs["r"]

        p_initial = kwargs.get(
            "p_initial",
            args[3] if len(args) > 3 else 0j
        )

        result = original_solver(*args, **kwargs)

        calls.append({
            "r": float(r),
            "p_initial": complex(p_initial),
            "result": None if result is None else complex(result)
        })

        return result

    try:
        S.solve_p_complex = traced_solver

        action = original_radial(
            OMEGA,
            M,
            complex(r_sp, 0.0),
            r_B,
            n=n
        )

    finally:
        S.solve_p_complex = original_solver

    # Reconstruct the selected continuation branch from the
    # actual successful production solver candidates.
    r_path = np.linspace(r_sp, r_B, n)

    by_r = {}
    for item in calls:
        key = round(item["r"], 11)
        by_r.setdefault(key, []).append(item)

    p_values = np.zeros(n, dtype=complex)
    fallback_used = np.zeros(n, dtype=bool)
    branch_flip = np.zeros(n, dtype=bool)
    seed_values = []

    previous = 0j

    for i, r in enumerate(r_path):
        key = round(float(r), 11)
        entries = by_r.get(key, [])

        if i == 0:
            p_values[i] = 0j
            continue

        successful = [
            x for x in entries
            if x["result"] is not None
        ]

        if not successful:
            raise RuntimeError(
                f"No successful p solution at i={i}, r={r}"
            )

        # A second call at the same radius indicates fallback.
        fallback_used[i] = len(entries) > 1

        p_new = successful[-1]["result"]

        if i == 1:
            seed_values.append({
                "r": float(r),
                "p_seed": entries[0]["p_initial"]
            })

        flipped = (
            abs(-p_new - previous)
            < abs(p_new - previous)
        )

        if flipped:
            p_new = -p_new
            branch_flip[i] = True

        p_values[i] = p_new
        previous = p_new

    # --------------------------------------------------------
    # Profile diagnostics
    # --------------------------------------------------------

    rows = []
    h_abs = []
    vr_values = []

    for i, (r, p) in enumerate(zip(r_path, p_values)):
        H = S.hamiltonian(OMEGA, p, M, float(r))
        vr = radial_velocity(OMEGA, p, float(r))

        h_abs.append(abs(H))
        vr_values.append(vr)

        rows.append({
            "N": n,
            "i": i,
            "r": float(r),
            "p_real": float(p.real),
            "p_imag": float(p.imag),
            "vr_real": float(vr.real),
            "vr_imag": float(vr.imag),
            "vr_abs": float(abs(vr)),
            "H_abs": float(abs(H)),
            "fallback_used": bool(fallback_used[i]),
            "branch_flip": bool(branch_flip[i]),
        })

    jumps = []

    for i in range(len(p_values) - 1):
        denominator = max(abs(p_values[i]), 1e-30)
        jumps.append(
            abs(p_values[i + 1] - p_values[i]) / denominator
        )

    j_max = max(jumps) if jumps else 0.0

    seed = seed_values[0] if seed_values else None
    delta_r = (r_B - r_sp) / (n - 1)

    # Above-LR saddle seed:
    # p_seed = delta_r * sqrt(Z_saddle)
    Z_saddle = (
        (seed["p_seed"] / delta_r)**2
        if seed is not None else None
    )

    summary = {
        "N": n,
        "action_real": float(complex(action).real),
        "action_imag": float(complex(action).imag),
        "p_RB_real": float(p_values[-1].real),
        "p_RB_imag": float(p_values[-1].imag),
        "vr_RB_real": float(vr_values[-1].real),
        "vr_RB_imag": float(vr_values[-1].imag),
        "vr_RB_abs": float(abs(vr_values[-1])),
        "H_abs_max": float(max(h_abs)),
        "H_abs_RB": float(h_abs[-1]),
        "J_max": float(j_max),
        "fallback_count": int(np.sum(fallback_used)),
        "branch_flip_count": int(np.sum(branch_flip)),
        "seed_real": (
            float(seed["p_seed"].real) if seed else None
        ),
        "seed_imag": (
            float(seed["p_seed"].imag) if seed else None
        ),
        "Z_saddle_real": (
            float(Z_saddle.real) if Z_saddle is not None else None
        ),
        "Z_saddle_imag": (
            float(Z_saddle.imag) if Z_saddle is not None else None
        ),
        "Re_p_RB_positive": bool(p_values[-1].real > 0),
        "Re_vr_RB_positive": bool(vr_values[-1].real > 0),
        "profile_warning_J_gt_0p5": bool(j_max > 0.5),
    }

    return rows, summary


# ------------------------------------------------------------
# Run
# ------------------------------------------------------------

all_rows = []
summaries = []

for n in N_VALUES:
    print(f"\nRunning radial profile N={n}")

    rows, summary = capture_profile(n)

    all_rows.extend(rows)
    summaries.append(summary)

    print(json.dumps(summary, indent=2))

# Raw radial profiles
profile_path = OUT / "radial_profiles.csv"

with open(profile_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
    writer.writeheader()
    writer.writerows(all_rows)

# Per-N summary
summary_path = OUT / "radial_summary.csv"

with open(summary_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
    writer.writeheader()
    writer.writerows(summaries)

# Metadata
solver_path = HERE / "stage5I_3_resonance_v2.py"
params_path = HERE / "stage5I_1_2_dispersion_radial_p.py"

metadata = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "m": M,
    "q": 4,
    "frequency_real_hz": F_ROOT.real,
    "frequency_imag_hz": F_ROOT.imag,
    "N_values": N_VALUES,
    "git_revision": git("rev-parse", "HEAD"),
    "git_status_porcelain": git("status", "--porcelain"),
    "solver_sha256": sha256(solver_path),
    "parameter_module_sha256": sha256(params_path),
    "frozen_tag_diff": git(
        "diff", "--stat", "expC-predictions-frozen", "HEAD",
        "--",
        "paper3/expC_prediction/stage5I_3_resonance_v2.py",
        "paper3/expC_prediction/stage5I_1_2_dispersion_radial_p.py"
    ),
    "method_note": (
        "Production radial_action_complex and solve_p_complex used. "
        "solve_p_complex calls intercepted for audit logging. "
        "Selected branch reconstructed using production nearest-branch rule."
    )
}

metadata_path = OUT / "metadata.json"

with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("\nAUDIT COMPLETE")
print("Output:", OUT)
print("Profiles:", profile_path)
print("Summary:", summary_path)
print("Metadata:", metadata_path)

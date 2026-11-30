# EXP C Numerical Audit: Above-Light-Ring First-Node Defect

## 1. Scope

This audit investigates the complex radial-action integration for the frozen EXP C root:

- m = -21
- q = 4
- Re(f) = 13.5747548966 Hz
- Im(f) = -0.0492679793 Hz
- Light-ring frequency = 13.4961987466 Hz
- r_sp = 0.01389395388318059
- r_B = 0.0373

The tested root is above the light ring. This audit does not modify the production solver or frozen prediction results.

## 2. Production/profile agreement

The production radial_action_complex() was evaluated at N = 150, 300, 600, 1200.

The production action agrees exactly, to the reported floating-point precision, with the independently recorded profile-based reconstruction at all four resolutions.

The production implementation initializes p_values to zero and p_previous to 0j, and does not solve the Hamiltonian equation at the initial node.

This confirms that the first-node behavior observed in the profile audit is present in production for this test case.

## 3. Endpoint Hamiltonian check

At r = r_sp:

|H(omega, 0, r_sp)| = 87.72427877054908

A nonzero Hamiltonian root was recovered:

p_star = 139.2910913173197 - 40.1225230197251 i

The opposite root -p_star was also recovered, consistent with the Hamiltonian being even in p. Multiple initial guesses converged to the same positive root, which was used for the audit continuation.

This establishes the existence of a nonzero numerical Hamiltonian root at the tested endpoint. It does not establish which boundary condition is physically appropriate.

## 4. First-node behavior

The production integration starts with p(r_sp) = 0 and solves the Hamiltonian equation at the next radial node. The first interval therefore connects the imposed zero value to a nonzero Hamiltonian solution.

The ordinary turning-point seed is used in this case; the saddle-point branch is not activated because |H_r| is much larger than the configured threshold.

## 5. Audit-only endpoint correction

An audit-only integration replaced the initial p = 0 value with p_star. The production solver was not modified.

Corrected actions:

| N | Re(S) | Im(S) |
|---:|---:|---:|
| 150 | 10.225938960245 | -0.274750039764 |
| 300 | 10.225925541416 | -0.274748818461 |
| 600 | 10.225922209419 | -0.274748516490 |
| 1200 | 10.225921379451 | -0.274748441351 |

The maximum Hamiltonian residual along the corrected profile is below 5e-10. The audit reports zero fallback events and zero branch-flip events.

For this tested root, successive action differences decrease by approximately a factor of four when N doubles. The measured ratios are approximately 4.03 and 4.01, consistent with second-order convergence for this corrected numerical integration.

Previously recorded production/profile actions:

| N | Re(S) | Im(S) |
|---:|---:|---:|
| 150 | 10.214998511564 | -0.271598665186 |
| 300 | 10.220473612139 | -0.273178401029 |
| 600 | 10.223200795640 | -0.273964618640 |
| 1200 | 10.224561807429 | -0.274356819322 |

The difference between the two actions is the trapezoidal endpoint contribution (h/2) * p_star. At N = 300, its magnitude is approximately 5.4e-3.

This equality follows algebraically from changing the first trapezoidal endpoint value. It is not treated as independent evidence.

## 6. Interpretation

For the tested m = -21, q = 4 above-light-ring root, the production radial-action integration contains a first-node inconsistency: the initial value p = 0 does not satisfy H = 0 at r_sp, whereas a nonzero Hamiltonian root exists there.

Replacing the initial value in an audit-only implementation produces a radial action with the observed second-order convergence for this test.

The audit demonstrates numerical sensitivity of the radial action to endpoint initialization. It does not establish that the nonzero root is the physically correct boundary condition.

## 7. Limitations

This result has been demonstrated for one above-light-ring root only.

The correction must not be applied automatically to below-light-ring cases, where r_minus is a genuine turning point and p = 0 is the turning-point condition.

No corrected resonance frequencies are claimed. The resonance root has not been recomputed using the audit-only endpoint treatment.

This audit does not explain the larger deviations from the author frequencies or the missing above-light-ring roots.

The small |Res| values in the frozen prediction CSV refer to the discretized equation as implemented; they do not independently validate the endpoint initialization.

The frozen EXP C predictions, frozen Git tag, and production solver remain unchanged.

A root-by-root audit, including below-light-ring controls and the other above-light-ring roots, remains pending.

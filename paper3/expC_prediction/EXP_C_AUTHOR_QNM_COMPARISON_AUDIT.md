# EXP C author-QNM comparison audit

**Status:** preliminary, independent comparison  
**Frozen prediction:** `expC-predictions-frozen`  
**Frozen input:** \(r_B = 37.3\ \mathrm{mm}\)  
**Scope:** author QNM frequencies versus the frozen WKB roots; this document does not modify the frozen prediction.

## 1. Source data and provenance

The author frequency file supplied for this audit is `qnms_EXP_C.csv`.

- Format: semicolon-separated, no header row.
- Column 1: azimuthal mode \(m\).
- Columns 2–7: author frequencies for branches \(q=1,\ldots,6\), in Hz.
- Blank trailing fields indicate that no frequency is listed for that branch.
- SHA-256 of the supplied file: `7dc01f7ef8a3ece2bf09bc5476c2db200b11084f37b656dbb80b3b8a38f39042`.

The frozen WKB predictions are read from `expC_predictions.csv` at tag `expC-predictions-frozen`. The frozen README states that \(r_B=37.3\) mm was assumed unchanged from EXP B. This value is retained here as historical provenance; it is not replaced by the later author clarification.

## 2. Direct branch-index comparison

The following table compares equal branch indices \(q\), not nearest-frequency matches. The author and WKB frequencies are in Hz; \(\Delta f=f_{\mathrm{WKB}}-f_{\mathrm{author}}\).

| m | q | Author QNM | Frozen WKB | Δf |
|---:|---:|---:|---:|---:|
| -13 | 1 | 8.955090 | 8.949193 | -0.005897 |
| -13 | 2 | 10.018107 | 10.015111 | -0.002996 |
| -13 | 3 | 10.654365 | 10.647963 | -0.006402 |
| -13 | 4 | 11.166476 | 11.286771 | +0.120295 |
| -5 | 1 | 6.089007 | 6.087355 | -0.001652 |
| -5 | 2 | 7.328638 | 7.320865 | -0.007772 |
| -5 | 3 | 8.142833 | 8.320668 | +0.177836 |
| -4 | 1 | 5.585280 | 5.590637 | +0.005358 |
| -4 | 2 | 6.914882 | 6.906147 | -0.008735 |
| -4 | 3 | 7.796386 | 8.054117 | +0.257731 |
| -4 | 4 | 8.457514 | 9.355765 | +0.898251 |

For these 11 equal-index pairs:

- MAE: **0.135720 Hz**
- Median absolute error: **0.007772 Hz**

The difference between the MAE and median is driven by a small number of large discrepancies. The median must not be presented alone as evidence of overall agreement.

## 3. Local branch-spacing normalization

For each author branch, define the local spacing as the smaller of the adjacent author-branch frequency gaps (using the sole adjacent gap at an endpoint). Define

\[
R_{m,q} =
\frac{|f_{\mathrm{WKB},m,q}-f_{\mathrm{author},m,q}|}
{\Delta f_{\mathrm{local},m,q}}.
\]

For the 11 pairs above:

| Threshold | Pairs with \(R\) at or below threshold |
|---:|---:|
| 0.10 | 7/11 (63.6%) |
| 0.25 | 7/11 (63.6%) |
| 0.50 | 10/11 (90.9%) |

This is a descriptive normalization, not a statistical confidence interval. It uses the author branch spacing as a local spectral scale. No WKB uncertainty has been assigned.

## 4. Root-count comparison for selected modes

| m | Author branches listed | Frozen WKB roots | Count difference (WKB − author) |
|---:|---:|---:|---:|
| -13 | 6 | 4 | -2 |
| -5 | 4 | 3 | -1 |
| -4 | 4 | 4 | 0 |

Equal-index comparison is provisional when branch counts differ. A missing root can shift the apparent rank correspondence of subsequent branches. The table does not establish that a particular author branch is physically absent from the WKB calculation; root completeness and branch identification remain to be audited.

## 5. Relationship to Fig. S5 digitization

The digitized blue markers from Fig. S5 are a separate evidence stream. They must not be treated as the author QNM CSV or as measured experimental PSD peaks. In the figure, blue lines are model predictions, orange curves are experimental PSD spectra, and the black line denotes the light-ring frequency.

The earlier rank/Hungarian comparison against digitized markers (38 forced pairs; MAE 0.022013 Hz; RMSE 0.057412 Hz; maximum absolute residual 0.260217 Hz) is not an independent validation of branch identity. For one-dimensional absolute-frequency costs, sorted rank assignment is an optimal assignment; the two methods are expected to agree. That analysis also had no rejection threshold and must remain distinct from the author-CSV comparison above.

## 6. Limitations and next work

1. Audit root-finding completeness before changing matching algorithms or model parameters.
2. Inspect how the code defines and orders the radial overtone index \(q\).
3. Determine whether the scan can miss roots, especially for branches with larger damping.
4. Reconcile the branch counts for \(m=-13\) and \(m=-5\), and the large high-branch discrepancies for \(m=-13,-5,-4\).
5. Inspect the original Fig. S5 digitization and its calibration separately; digitization uncertainty must not be conflated with WKB error.
6. Any recalculation using \(r_B=37.5\) mm must be a separate post-hoc audit. Do not overwrite `expC_predictions.csv` or move the `expC-predictions-frozen` tag.

## 7. Interpretation

The frozen WKB calculation reproduces several low-index author branches closely, while some higher-index branches show substantial frequency discrepancies. The selected modes also expose branch-count differences. This is evidence of partial frequency agreement, not a complete reproduction of the author QNM spectrum. The primary unresolved issue is root completeness and branch identification, not whether rank or Hungarian matching is preferable.

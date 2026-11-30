# EXP C all-58 rank-slot comparison

**Frequency units:** Hz. Radius units: mm. `rB37p3mm` means \(r_B=37.3\) mm; `rB37p5mm` means \(r_B=37.5\) mm.

The table compares the 58 frozen WKB entries with author CSV frequencies by **ascending column position only**. The author CSV has no header identifying physical branch indices, so `author_column_slot` is not a confirmed author overtone number. `author_branch_q_confirmed` is therefore `False` for every row.

## Leading summary (56 validated same-root positions)

| Metric | \(r_B=37.3\) mm | \(r_B=37.5\) mm |
|---|---:|---:|
| Validated same-root positions | 56 | 56 |
| MAE | 30.9 mHz | 42.8 mHz |
| Median absolute difference | 6.4 mHz | 22.3 mHz |
| Slots 1–2 within 10 mHz | 36/36 | 2/36 |

The 56 positions are the `CONTINUED` and `RECOVERED_ALT_SEED` records in the post-hoc \(r_B=37.5\) mm root audit. One entry is `NEW_BRANCH_FOUND` and is not treated as a same-root continuation; one entry is `UNRESOLVED`. These are not silently counted as validated same-root pairs.

## R normalization

For descriptive context only, \(R=|f_\mathrm{WKB}-f_\mathrm{author}|/\Delta f_\mathrm{local}\), where the local spacing is the nearest adjacent author-frequency spacing within the same row. R thresholds are not confidence levels and do not establish physical branch identity.

## Provenance and limitations

- Frozen WKB values come from `expC_predictions.csv` at `expC-predictions-frozen`, using \(r_B=37.3\) mm.
- \(r_B=37.5\) mm values come from the separate post-hoc targeted audit. They do not replace the frozen prediction.
- The author CSV is headerless. Its frequency columns are ordered by frequency in the supplied file, but their physical \(q\) labels have not been confirmed.
- This is a rank-slot comparison, not a confirmed mode-by-mode comparison.

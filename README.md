# Beehive Consensus-Discovery Analysis

Analysis code and fold-level results for cross-hive acoustic queen-presence detection,
with a leakage-aware separation of descriptor discovery and prediction.

The accompanying manuscript is: "Quantifying the Consensus-Discovery Gap in Cross-Hive
Acoustic Queen-Presence Detection: A Leakage-Aware Methodology."

## Contents

| Path | Description |
|---|---|
| `analysis/` | Executable analysis: feature engineering, screening, selection, evaluation, comparators, threshold grid, nonlinear models, full-pipeline label-shift null, size-matched top-10 drivers, robustness controls, and unit tests |
| `reference_results/` | Measured outputs for inspection without fitting: fold metrics, predictions, atlas and per-fit selections, tuning records, null tables and control results |
| `R1_8_Upstream_Ablations/` | Recording-level checkpoint (acoustic summaries and causal indicators) with the frame hash validated on load |
| `historical/` | Reviewed-protocol materials and the 49 circular-shift plan table used by the full-pipeline null |
| `inputs/` | Recording-level environment table for the Section VIII-E baselines |
| `run_source/` | The exact original `features.py` for hash comparison |

## Environment

Python 3.12. From `analysis/`, install the pinned packages:

```bash
python -m pip install -r requirements.txt
```

## Reproduction

Run the following commands in order from `analysis/`:

```bash
python -m unittest -v test_reanalysis     # sanity tests (8/8)
python run_primary.py                     # revised protocol: atlas + per-fold selector
python round2_comparisons.py              # size-matched cap_10, nesting control, component ablations
python conventional.py                    # SFS and ElasticNet comparators
python threshold_sensitivity.py           # 3 x 3 screening-threshold grid
python multimodel.py .. ../reference_results/full ../multimodel   # LR/RF/MLP on the atlas
```

Size-matched (ten-descriptor) follow-ups:

```bash
python multimodel_cap10.py                # RF/MLP on the size-matched selections
python conventional_k10.py                # SFS with the stop rule of ten
python threshold_sensitivity_k10.py       # threshold grid with the ten-descriptor selector
python ablations_k10.py                   # ten-descriptor local branch of the ablations
python nesting_k10.py                     # equal-size inner-validation control
```

Full-pipeline label-shift null (49 plans, resumable):

```bash
python full_null.py --identity-canary
python full_null.py --workers 12
python full_null.py --summarize
python full_null.py --audit
python full_null_k10.py --workers 12      # matched branch at the size-matched cap
python full_null_k10.py --canary          # must reproduce 0.5165350490788285 exactly
python full_null_k10.py --summarize
```

New runs write to `analysis/results_v1*` and reproduce the values in `reference_results/`.
The public audio source is cited in the manuscript (Section III); no raw audio is required for
the predictive experiments. The labels are sampled from the public Beehive Sounds dataset.

## License

MIT — see [LICENSE](LICENSE).

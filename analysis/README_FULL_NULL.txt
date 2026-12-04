Full-pipeline circular-shift analysis
From the extracted supplement's analysis directory, use the pinned Python environment from README.txt.
python full_null.py --identity-canary
python full_null.py --workers 8
python full_null.py --summarize
python full_null.py --audit
Re-running resumes completed plans. Use --retry-failed for stored execution errors. Empty-consensus outcomes are retained. The shipped reference tables and predictions are under reference_results/full_null/. New runs write to analysis/results_v1_fullnull/.

Size-matched matched branch (final round): after the main null, recompute the training-local branch with the ten-descriptor cap from the cached screening:
python full_null_k10.py --workers 12
python full_null_k10.py --canary
python full_null_k10.py --summarize
The zero-shift canary must reproduce the size-matched comparator exactly (matched macro-F1 0.5165350490788285). Shipped outputs are under reference_results/full_null_k10/ (combined table full_pipeline_null_k10_rows.csv) and the canary row under full_null_k10_canary/.

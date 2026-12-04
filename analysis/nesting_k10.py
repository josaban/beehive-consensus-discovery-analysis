"""Nesting control at the size-matched size: share the outer ten-feature
selections and baseline during inner tuning; compare with local refitting.

Run from analysis/ with the pinned environment; writes
results_v1/outer_shared_nesting_control_k10.csv. --check reproduces the
stored variant of the control from reference_results.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from features import Data, path
from selection import Config
from evaluation import choose, fit_predict, metrics, C_GRID


def shared_control(d, src_dir, out_csv, k):
    cfg = Config(k=k)
    rows = []
    ref = path(src_dir)
    for outer in d.hives:
        fit = [h for h in d.hives if h != outer]
        names = json.loads((ref / 'nested_selector' / f'outer_{outer}' / 'outer_features.json').read_text())[:k]
        x = d.selected(names, fit)
        tr = d.fit_mask(fit)
        candidates = []
        for c in C_GRID:
            p = np.full(len(d.y), np.nan)
            for val in fit:
                mask = d.groups == val
                p[mask] = fit_predict(x, d.y, tr & ~mask, mask, c, cfg.seed)
            best, _ = choose(d.y[tr], p[tr], d.groups[tr])
            candidates.append((best['pooled_score'], -c, best['threshold']))
        _, neg_c, t = max(candidates)
        p = fit_predict(x, d.y, tr, ~tr, -neg_c, cfg.seed)
        rows.append(dict(hive=outer, C=-neg_c, threshold=t, **metrics(d.y[~tr], p, t)))
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='reproduce the stored thirteen-feature control')
    args = ap.parse_args()
    d = Data.load(ROOT)
    (HERE / 'results_v1').mkdir(exist_ok=True, parents=True)
    if args.check:
        k13 = shared_control(d, ROOT / 'reference_results/full', HERE / 'results_v1/outer_shared_nesting_control_check.csv', 13)
        old = pd.read_csv(ROOT / 'reference_results/outer_shared_nesting_control.csv')
        print('k13 check: stored macro', old.macro_f1.mean(), 'reproduced', k13.macro_f1.mean(),
              '| stored ab', old.absent_f1.mean(), 'reproduced', k13.absent_f1.mean())
    k10 = shared_control(d, ROOT / 'reference_results/cap_10', HERE / 'results_v1/outer_shared_nesting_control_k10.csv', 10)
    print('k10 shared: mean macro_f1', round(k10.macro_f1.mean(), 6), 'mean absent_f1', round(k10.absent_f1.mean(), 6))
    print(k10[['hive', 'C', 'threshold', 'macro_f1', 'absent_f1']])

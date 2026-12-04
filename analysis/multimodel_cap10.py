"""Refit LR/RF/MLP on the size-matched nested selections (cap_10).

Run from analysis/ with the pinned environment:

    python multimodel_cap10.py

Optionally pass (checkpoint_root, reference, output) explicitly, e.g.
    python multimodel_cap10.py .. ../reference_results/cap_10 ../analysis/results_v1/multimodel_cap10
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from features import Data, path
from evaluation import choose, metrics
from multimodel import predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint_root', nargs='?', default=str(ROOT))
    parser.add_argument('reference', nargs='?', default=str(ROOT / 'reference_results/cap_10'))
    parser.add_argument('output', nargs='?', default=str(HERE / 'results_v1/multimodel_cap10'))
    args = parser.parse_args()
    d = Data.load(args.checkpoint_root)
    ref = path(args.reference)
    out = path(args.output)
    out.mkdir(exist_ok=True, parents=True)
    scores, preds = [], []
    for h in d.hives:
        folder = ref / 'nested_selector' / f'outer_{h}'

        def read(name):
            return json.loads((folder / name).read_text())
        test = d.groups == h
        splits = []
        for item in read('inner_contracts.json'):
            fit = item['fit_hives']
            v = item['validation_hive']
            splits.append((d.selected(item['features'], fit), d.fit_mask(fit), d.groups == v))
        outer = d.selected(read('outer_features.json'), [g for g in d.hives if g != h])
        for model, grid in [('LR', [.1, 1., 10.]), ('RF', [None]),
                            ('MLP', [(a, w) for a in [.001, .01] for w in [32, 64]])]:
            candidates = []
            for param in grid:
                oof = np.full(len(test), np.nan)
                for x, tr, va in splits:
                    oof[va] = predict(model, param, x, d.y, tr, va)
                best, curve = choose(d.y[~test], oof[~test], d.groups[~test])
                mean = curve.sort_values(['pooled_score', 'macro_f1', 'threshold'],
                                         ascending=[False, False, True]).iloc[0]
                ts = {'fixed': .5, 'minimax': best['threshold'], 'mean': mean.threshold,
                      'prior': np.clip(np.quantile(oof[~test], (d.y[~test] == 0).mean()), .01, .99)}
                candidates.append((best['pooled_score'], param, ts))
            _, param, ts = max(candidates, key=lambda x: x[0])
            prob = predict(model, param, outer, d.y, ~test, test)
            for mode, t in ts.items():
                m = metrics(d.y[test], prob, t)
                scores.append(dict(branch='nested_selector', hive=h, model=model, mode=mode,
                                   threshold=t, param=str(param),
                                   ap=average_precision_score(1 - d.y[test], 1 - prob), **m))
            pred = d.frame.loc[test, ['dt', 'orig_file', 'queen_presence']].copy()
            pred = pred.assign(branch='nested_selector', hive=h, model=model, prob=prob, threshold=ts['minimax'])
            preds.append(pred)
        print('nested_selector', h, flush=True)
    df = pd.DataFrame(scores)
    old = pd.read_csv(ref / 'per_fold_metrics.csv').query("branch=='nested_selector'").set_index('outer_test').sort_index()
    new = df.query("model=='LR' and mode=='minimax'").set_index('hive').sort_index()
    for col in ['threshold', 'macro_f1', 'absent_TP', 'absent_FP']:
        np.testing.assert_allclose(old[col], new[col])
    df.to_csv(out / 'metrics.csv', index=False)
    pd.concat(preds).to_csv(out / 'predictions.csv', index=False)
    print('OK', out)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()

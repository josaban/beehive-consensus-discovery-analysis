"""Threshold sensitivity with the size-matched k=10 local selector.

Run from analysis/ after the primary analysis produced results_v1 (python run_primary.py).
Reads the cached screening of results_v1/full and writes results_v1/thresholds_k10/.
"""
from dataclasses import replace
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from features import Data, path, write_json
from evaluation import run
from selection import Config, prune


class Grid10:
    def __init__(self, base, delta, hive):
        self.base = base
        self.data = base.data
        self.cfg = replace(base.cfg, class_delta=delta, hive_delta=hive, k=10)
        self.out = base.out.parent / 'thresholds_k10' / f'{delta}_{hive}'
        self.out.mkdir(parents=True, exist_ok=True)
        self.signature = f'{base.signature}-k10-{delta}-{hive}'
        self.pilot = False

    def select(self, hives):
        fit = tuple(sorted(hives))
        key = 'fit_' + '_'.join(map(str, fit))
        target = self.out / key
        target.mkdir(exist_ok=True)
        if (target / 'features.json').exists():
            return json.loads((target / 'features.json').read_text()), pd.read_csv(target / 'pool.csv')
        original = self.base.out / key
        raw = pd.read_csv(original / 'all_screen_summary.csv.gz')
        n = len(fit) * (len(fit) - 1) // 2
        eligible = []
        for f in original.glob('block_*.csv.gz'):
            b = pd.read_csv(f, usecols=['feature', 'p', 'delta', 'hive'])
            b = b.loc[np.isfinite(b[['p', 'delta', 'hive']]).all(axis=1)]
            counts = b.groupby('feature').size()
            eligible.extend(counts.index[counts == n])
        a = raw[raw.feature.isin(eligible) & (raw.q_max <= self.cfg.q_max) &
                (raw.effect_worst >= self.cfg.class_delta) & (raw.hive_worst <= self.cfg.hive_delta) &
                ((raw.delta_min > 0) | (raw.delta_max < 0))].copy()
        a.to_csv(target / 'pool.csv', index=False)
        names, _ = prune(self.data, a, [fit], self.cfg, cap=self.cfg.k) if len(a) else ([], None)
        write_json(target / 'features.json', names)
        return names, a


if __name__ == '__main__':
    from types import SimpleNamespace
    r = path(HERE / 'results_v1')
    d = Data.load(ROOT)
    base = SimpleNamespace(data=d, out=r / 'full', cfg=Config(), signature='k10-rethreshold', pilot=False)
    for delta in [.4, .474, .55]:
        for hive in [.1, .147, .2]:
            if (delta, hive) == (.474, .147):
                continue
            e = Grid10(base, delta, hive)
            print(delta, hive, run(e), flush=True)

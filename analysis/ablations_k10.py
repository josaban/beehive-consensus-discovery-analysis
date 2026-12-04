"""Component ablations with the size-matched k=10 local selector.

Run from analysis/ after round2_comparisons.py produced the ablation branches in
results_v1 (no_indicators, no_cross_record_temporal, no_hourly, no_pruning, no_hive_gate).
Reads the cached screening of each branch and writes results_v1/<branch>_k10/.
"""
from dataclasses import replace
from pathlib import Path
import json
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from features import Data, path, write_json
from evaluation import run
from selection import Config, prune


class ReGrid:
    """Recompute local selections from the cached screening of an existing branch."""

    def __init__(self, base, out_dir):
        self.base = base
        self.data = base.data
        self.cfg = replace(base.cfg, k=10)
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.signature = base.signature + '-k10'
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
        a = raw[raw.strict_pass].copy()
        a.to_csv(target / 'pool.csv', index=False)
        names, _ = prune(self.data, a, [fit], self.cfg, cap=self.cfg.k) if len(a) else ([], None)
        write_json(target / 'features.json', names)
        return names, a


if __name__ == '__main__':
    from types import SimpleNamespace
    r = path(HERE / 'results_v1')
    d = Data.load(ROOT)
    for name, opts in [('no_indicators', dict(indicators=False)),
                       ('no_cross_record_temporal', dict(indicators=False, temporal=False)),
                       ('no_hourly', dict(hourly=False)),
                       ('no_pruning', dict(pruning=False)),
                       ('no_hive_gate', dict(enforce_hive=False))]:
        cfg = replace(Config(), **opts)
        base = SimpleNamespace(data=d, out=r / name, cfg=cfg, signature=f'k10-{name}', pilot=False)
        exp = ReGrid(base, r / f'{name}_k10')
        print(name, run(exp), flush=True)

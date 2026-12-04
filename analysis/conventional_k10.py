"""Forward selection (SFS) with the size-matched stop rule of ten.

Run from analysis/ after the primary analysis produced results_v1 (python run_primary.py).
Reads the stored strict pools of results_v1/full and writes results_v1/sfs10/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from features import Data, path, write_json
from evaluation import run
from selection import Config, prune
from conventional import Conventional, model


class SFS10(Conventional):
    def __init__(self, base):
        super().__init__(base, 'sfs10')
        self.signature = base.signature + '-sfs10-v1'

    def select(self, hives):
        fit = tuple(sorted(hives))
        file = self.out / ('features_' + '_'.join(map(str, fit)) + '.json')
        if file.exists():
            _, pool = self.base.select(fit)
            return json.loads(file.read_text())['features'], pool
        _, pool = self.base.select(fit)
        names, _ = prune(self.data, pool, [fit], self.cfg, cap=50)
        if not names:
            return [], None
        x = self.data.selected(names, fit).loc[self.data.fit_mask(fit)].to_numpy()
        groups = self.data.groups[self.data.fit_mask(fit)]
        y = self.data.y[self.data.fit_mask(fit)]

        def score(cols, c, ratio):
            from evaluation import metrics
            scores = []
            oof = np.empty(len(y))
            for h in fit:
                v = groups == h
                m = model(c, ratio).fit(x[~v][:, cols], y[~v])
                oof[v] = m.predict_proba(x[v][:, cols])[:, 1]
                scores.append(metrics(y[v], oof[v])['macro_f1'])
            return metrics(y, oof)['macro_f1'], np.std(scores, ddof=1) / np.sqrt(len(scores))

        trace = []
        cols = []
        while len(cols) < min(10, len(names)):
            best = max((score(cols + [j], 1., 0.)[0], -j) for j in range(len(names)) if j not in cols)
            cols.append(-best[1])
            trace.append(dict(step=len(cols), score=best[0], feature=names[cols[-1]]))
        selected = [names[i] for i in cols]
        write_json(file, dict(fit=fit, strict_pool=len(pool), shortlist=names, features=selected, trace=trace))
        return selected, pool


if __name__ == '__main__':
    from types import SimpleNamespace
    r = path(HERE / 'results_v1')
    d = Data.load(ROOT)

    def base_select(fit):
        key = 'fit_' + '_'.join(map(str, fit))
        folder = path(r / 'full') / key
        feats = json.loads((folder / 'selection.json').read_text())['features']
        pool = pd.read_csv(folder / 'strict_pool.csv')
        return feats, pool

    base = SimpleNamespace(data=d, out=r / 'full', cfg=Config(k=10), signature='k10-sfs', pilot=False, select=base_select)
    with threadpool_limits(limits=1):
        print('sfs10', run(SFS10(base)), flush=True)

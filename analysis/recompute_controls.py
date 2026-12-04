"""Recompute the robustness controls (VIII-A, VIII-C, VIII-D, VIII-E) on the revised protocol.

All controls use the revised ten-descriptor atlas and the revised nested LR protocol:
features are regenerated per fit set (inner 2-hive hourly reference, final 3-hive reference),
C in {0.1,1,10}, 197-threshold minimax rule. Descriptor discovery is never re-run.

Outputs go to analysis/results_v1_controls/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from features import Data
from evaluation import C_GRID, THRESHOLDS, fit_predict, metrics, choose

HIVES = [1, 3, 4, 5]
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'results_v1_controls'
OUT.mkdir(exist_ok=True)

data = Data.load(ROOT)
ATLAS = json.loads((ROOT / 'reference_results/full/atlas_features.json').read_text(encoding='utf-8'))
assert len(ATLAS) == 10


def fit_sets(outer):
    tr_hives = [h for h in HIVES if h != outer]
    return [tuple([h for h in tr_hives if h != val]) for val in tr_hives] + [tuple(tr_hives)]


_CACHE = {}


def generate_features(outer, features=None):
    """Features per fit set, regenerated under each fit's own hourly reference (revised protocol)."""
    feats = ATLAS if features is None else list(features)
    x_by_fit = {}
    for fit in fit_sets(outer):
        key = (outer, tuple(sorted(fit)), tuple(feats))
        if key not in _CACHE:
            _CACHE[key] = data.selected(feats, list(fit))
        x_by_fit[tuple(fit)] = _CACHE[key]
    return x_by_fit


def run_tuned(x_by_fit, y, groups, outer, seed=42):
    """Inner grouped OOF tuning + held-out scoring, mirroring evaluate_outer's atlas branch."""
    tr_hives = [h for h in HIVES if h != outer]
    tr = np.isin(groups, tr_hives)
    test = groups == outer
    oof = {c: np.full(len(y), np.nan) for c in C_GRID}
    for val in tr_hives:
        fit = tuple([h for h in tr_hives if h != val])
        fit_mask = np.isin(groups, list(fit))
        va = groups == val
        x = x_by_fit[fit]
        for c in C_GRID:
            oof[c][va] = fit_predict(x, y, fit_mask, va, c, seed)
    rows = []
    for c in C_GRID:
        best, _ = choose(y[tr], oof[c][tr], groups[tr])
        rows.append(dict(C=c, pooled_score=best['pooled_score'], threshold=best['threshold']))
    table = pd.DataFrame(rows).sort_values(['pooled_score', 'C'], ascending=[False, True], kind='stable')
    b = table.iloc[0]
    x = x_by_fit[tuple(tr_hives)]
    p = fit_predict(x, y, tr, test, float(b.C), seed)
    m = metrics(y[test], p, float(b.threshold))
    m['absent_average_precision'] = float(average_precision_score(1 - y[test], 1 - p))
    return m


def intact_reference():
    rows = []
    for outer in HIVES:
        x_by_fit = generate_features(outer)
        m = run_tuned(x_by_fit, data.y, data.groups, outer)
        rows.append(dict(outer=outer, **m))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'intact_atlas_reference.csv', index=False)
    return df


def control_A_permutation(n=100, seed=42):
    rng = np.random.default_rng(seed)
    per_fold_x = {outer: generate_features(outer) for outer in HIVES}
    rec = []
    t0 = time.perf_counter()
    for rep in range(n):
        folds = []
        for outer in HIVES:
            tr = np.isin(data.groups, [h for h in HIVES if h != outer])
            y = data.y.copy()
            y[tr] = rng.permutation(y[tr])
            m = run_tuned(per_fold_x[outer], y, data.groups, outer)
            folds.append(m['macro_f1'])
        rec.append(dict(rep=rep, macro_f1=float(np.mean(folds))))
        if (rep + 1) % 10 == 0:
            print('A perm', rep + 1, '/', n, flush=True)
    df = pd.DataFrame(rec)
    df.to_csv(OUT / 'control_A_permutation.csv', index=False)
    print('A done in %.0f s' % (time.perf_counter() - t0))
    return df
def _shuffle_rows(x, hives, rng):
    for h in hives:
        idx = np.flatnonzero(data.groups == h)
        x.iloc[idx, :] = x.iloc[rng.permutation(idx), :].to_numpy()
    return x


def control_D_row_shuffle(seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for outer in HIVES:
        x_by_fit = generate_features(outer)
        shuffled = {}
        for fit, x in x_by_fit.items():
            x2 = x.copy()
            _shuffle_rows(x2, list(fit), rng)
            shuffled[fit] = x2
        m = run_tuned(shuffled, data.y, data.groups, outer)
        rows.append(dict(outer=outer, **m))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'control_D_row_shuffle.csv', index=False)
    return df

def _universe_names():
    """Analytical enumeration of the full generated candidate universe (names only)."""
    names = []
    for p in data.parents:
        names.append(p)
        names.append(p + '_deseas')
        for w in ('6h', '12h', '24h'):
            for op in ('mean', 'std', 'min', 'max', 'range', 'median'):
                names.append(f'{p}_deseas_rolling_{op}_{w}')
            names.append(f'{p}_deseas_lag_{w}')
            names.append(f'{p}_deseas_rel_change_{w}')
    return names


def _profile(name):
    head = name.split('_deseas')[0]
    family = head.split('_', 1)[0]
    band = None
    parts = head.split('_')
    if len(parts) > 1 and parts[1].isdigit():
        band = int(parts[1])
    ind = None
    for token in ('RSI', 'MACD_Signal', 'MACD_Hist', 'Zscore', 'RV'):
        if f'_{token}' in head or head.endswith(token):
            ind = token
            break
    if ind is None and '_MACD' in head:
        ind = 'MACD'
    has_deseas = '_deseas' in name
    return family, band, ind, has_deseas


def control_C_random_family(n=100, seed=42):
    rng = np.random.default_rng(seed)
    universe = _universe_names()
    atlas_set = set(ATLAS)
    pool = [nm for nm in universe if nm not in atlas_set]
    groups = {}
    for nm in pool:
        groups.setdefault(_profile(nm), []).append(nm)
    atlas_profiles = [_profile(a) for a in ATLAS]
    rec = []
    for rep in range(n):
        chosen = []
        ok = True
        for prof in atlas_profiles:
            cand = [c for c in groups.get(prof, []) if c not in chosen]
            if not cand:
                fam, band, ind, des = prof
                cand = [c for c in pool if _profile(c)[0] == fam and _profile(c)[2] == ind
                        and _profile(c)[3] == des and c not in chosen]
            if not cand:
                fam, band, ind, des = prof
                cand = [c for c in pool if _profile(c)[0] == fam and c not in chosen]
            if not cand:
                ok = False
                break
            chosen.append(str(rng.choice(cand)))
        if not ok:
            continue
        folds = []
        for outer in HIVES:
            x_by_fit = generate_features(outer, features=chosen)
            m = run_tuned(x_by_fit, data.y, data.groups, outer)
            folds.append(m['macro_f1'])
        rec.append(dict(rep=rep, macro_f1=float(np.mean(folds)),
                        features=';'.join(chosen)))
        if (rep + 1) % 10 == 0:
            print('C random', rep + 1, '/', n, flush=True)
    df = pd.DataFrame(rec)
    df.to_csv(OUT / 'control_C_random_family.csv', index=False)
    return df




def _time_parts():
    """Ciklicka vremenska kodiranja — ista kao povijesna kontrola (sin/cos)."""
    f = data.frame
    t = pd.to_datetime(f['dt'])
    clock = pd.DataFrame({
        'hour_sin': np.sin(2 * np.pi * t.dt.hour.fillna(0) / 24.0),
        'hour_cos': np.cos(2 * np.pi * t.dt.hour.fillna(0) / 24.0),
        'dow_sin': np.sin(2 * np.pi * t.dt.dayofweek.fillna(0) / 7.0),
        'dow_cos': np.cos(2 * np.pi * t.dt.dayofweek.fillna(0) / 7.0),
        'doy_sin': np.sin(2 * np.pi * t.dt.dayofyear.fillna(1) / 366.0),
        'doy_cos': np.cos(2 * np.pi * t.dt.dayofyear.fillna(1) / 366.0),
    }).reset_index(drop=True)
    hours = pd.Series(np.nan, index=f.index)
    for h in HIVES:
        mask = (f['hive_number'] == h).to_numpy()
        start = t[mask].min()
        hours[mask] = (t[mask] - start).dt.total_seconds() / 3600.0
    rel = pd.DataFrame({'hours_since_start': hours, 'days_since_start': hours / 24.0}).reset_index(drop=True)
    return clock, rel


def _meta_parts():
    columns = ['hive temp', 'hive humidity', 'hive pressure', 'weather temp',
               'weather humidity', 'weather pressure', 'wind speed']
    meta = pd.read_csv(ROOT / 'inputs' / 'recording_environment.csv').set_index(
        'orig_file', verify_integrity=True)
    # Keep missing values until fit_predict fits its imputer on training rows.
    return meta.loc[data.frame['orig_file'], columns].apply(
        pd.to_numeric, errors='raise').reset_index(drop=True)


def build_baseline(kind):
    clock, rel = _time_parts()
    if kind == 'clock':
        return clock
    if kind == 'elapsed':
        return rel
    if kind == 'combined':
        return pd.concat([clock, rel], axis=1)
    meta = _meta_parts()
    if kind == 'metadata':
        return meta
    return pd.concat([clock, meta], axis=1)  # time+metadata


def control_E_baselines():
    rows = []
    for kind in ['clock', 'elapsed', 'combined', 'metadata', 'meta_time']:
        x = build_baseline(kind)
        folds = []
        for outer in HIVES:
            x_by_fit = {tuple(fit): x for fit in fit_sets(outer)}
            m = run_tuned(x_by_fit, data.y, data.groups, outer)
            folds.append(m)
        s = pd.DataFrame(folds)
        s['baseline'] = kind
        s.to_csv(OUT / f'control_E_{kind}.csv', index=False)
        rows.append(dict(baseline=kind,
                         macro_f1=float(s.macro_f1.mean()),
                         absent_f1=float(s.absent_f1.mean()),
                         abPR_AUC=float(s.absent_average_precision.mean())))
        print(kind, 'done', flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'control_E_summary.csv', index=False)
    return rows


if __name__ == '__main__':
    ref = intact_reference()
    print('INTACT atlas per-fold:', dict(zip(ref.outer, ref.macro_f1.round(4))))
    print('INTACT mean:', round(ref.macro_f1.mean(), 6))
    a = pd.read_csv(OUT / 'control_A_permutation.csv') if (OUT / 'control_A_permutation.csv').exists() else control_A_permutation()
    print('A: mean %.3f std %.3f max %.3f | observed %.3f' %
          (a.macro_f1.mean(), a.macro_f1.std(), a.macro_f1.max(), ref.macro_f1.mean()))
    d = pd.read_csv(OUT / 'control_D_row_shuffle.csv') if (OUT / 'control_D_row_shuffle.csv').exists() else control_D_row_shuffle()
    print('D: per-fold macro-F1', dict(zip(d.outer, d.macro_f1.round(3))))
    print('D: mean drop vs intact:', round((ref.macro_f1.mean() - d.macro_f1.mean()), 3))
    c = pd.read_csv(OUT / 'control_C_random_family.csv') if (OUT / 'control_C_random_family.csv').exists() else control_C_random_family()
    print('C: mean %.3f std %.3f max %.3f | observed %.3f | broj skupova %d' %
          (c.macro_f1.mean(), c.macro_f1.std(), c.macro_f1.max(), ref.macro_f1.mean(), len(c)))
    e = control_E_baselines()
    print('E summary:', e)


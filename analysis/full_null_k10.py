"""Recompute the matched (training-local) branch of the full-pipeline label-shift null
with the size-matched cap of ten descriptors.

The atlas branch and the cached screening of each shifted plan are left untouched;
only the local per-fold selections (re-pruned to ten from the stored strict pools)
and their LR fits are regenerated under the shifted labels.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from features import Data, path
from selection import Config, prune
from evaluation import choose, fit_predict, metrics, C_GRID

HIVES = [1, 3, 4, 5]
PLAN_FILE = 'historical/R2_2_full_pipeline_null_replicates.csv'
NULL_DIR = 'results_v1_fullnull'
K10_DIR = 'results_v1_fullnull_k10'

ATLAS_OBS = 0.7738350762502246
MATCHED_OBS_K10 = 0.5165350490788285
GAP_OBS_K10 = ATLAS_OBS - MATCHED_OBS_K10


def shifted_frame(frame: pd.DataFrame, offsets: dict) -> pd.DataFrame:
    df = frame.copy()
    y = df['queen_presence'].to_numpy(dtype=int).copy()
    for hive in HIVES:
        mask = df['hive_number'].to_numpy() == hive
        before = y[mask].copy()
        y[mask] = np.roll(before, int(offsets[hive]))
        if not np.array_equal(np.bincount(before, minlength=2), np.bincount(y[mask], minlength=2)):
            raise AssertionError('Shift failed to preserve class counts')
    df['queen_presence'] = y
    return df


def k10_select(data, cache_dir: Path, fit, cfg) -> list:
    key = 'fit_' + '_'.join(map(str, fit))
    f = cache_dir / (key + '_k10.json')
    if f.exists():
        return json.loads(f.read_text(encoding='utf8'))['features']
    src = cache_dir / key / 'all_screen_summary.csv.gz'
    raw = pd.read_csv(src)
    pool = raw[raw.strict_pass]
    names, _ = prune(data, pool, [fit], cfg, cap=10) if len(pool) else ([], None)
    f.write_text(json.dumps({'features': names}), encoding='utf8')
    return names

def plan_local_k10(job) -> dict:
    replicate, offsets, source_root, null_root, out_root = job
    out = Path(out_root) / f'null_{replicate:02d}'
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(null_root) / f'null_{replicate:02d}'
    rowf = out / 'row_k10.json'
    if rowf.exists():
        return json.loads(rowf.read_text(encoding='utf8'))
    t0 = time.perf_counter()
    try:
        pristine = Data.load(source_root)
        data = Data(shifted_frame(pristine.frame, offsets), pristine.original_parents, source_hash=None)
        cfg = Config(k=10)
        records = []
        for outer in HIVES:
            training = [h for h in HIVES if h != outer]
            final_features = k10_select(data, cache, training, cfg)
            rec = dict(outer_test=outer, n_features=len(final_features))
            if not final_features:
                records.append(dict(**rec, status='empty_outer_selection'))
                continue
            outer_mask = data.fit_mask(training)
            test = data.groups == outer
            oof = {c: np.full(len(data.y), np.nan) for c in C_GRID}
            failed = False
            for validation in training:
                fit = [h for h in training if h != validation]
                selected = k10_select(data, cache, fit, cfg)
                if not selected:
                    rec['status'] = 'empty_inner_selection'
                    failed = True
                    break
                x = data.selected(selected, fit, hourly=cfg.hourly, temporal=cfg.temporal)
                tr = data.fit_mask(fit)
                va = data.groups == validation
                for c in C_GRID:
                    oof[c][va] = fit_predict(x, data.y, tr, va, c, cfg.seed)
            if failed:
                records.append(dict(**rec, status=rec.get('status', 'empty_inner_selection')))
                continue
            tuning = []
            for c in C_GRID:
                best, _ = choose(data.y[outer_mask], oof[c][outer_mask], data.groups[outer_mask])
                tuning.append(dict(C=c, **best))
            table = pd.DataFrame(tuning).sort_values(['pooled_score', 'C'], ascending=[False, True], kind='stable')
            best = table.iloc[0]
            x = data.selected(final_features, training, hourly=cfg.hourly, temporal=cfg.temporal)
            probability = fit_predict(x, data.y, outer_mask, test, float(best.C), cfg.seed)
            m = metrics(data.y[test], probability, float(best.threshold))
            records.append(dict(**rec, status='ok', C=float(best.C), threshold=float(best.threshold), **m))
        complete = len(records) == 4 and all(r['status'] == 'ok' for r in records)
        macro = float(np.mean([r['macro_f1'] for r in records])) if complete else None
        ab = float(np.mean([r['absent_f1'] for r in records])) if complete else None
        atlas_row = json.loads((cache / 'row.json').read_text(encoding='utf8'))
        gap = atlas_row['atlas_macro_f1_raw'] - macro if complete and atlas_row.get('atlas_macro_f1_raw') is not None else None
        row = dict(replicate=replicate, matched_macro_f1_raw=macro, matched_absent_f1_raw=ab,
                   matched_complete=complete, gap_macro_f1_raw=gap,
                   elapsed_seconds=time.perf_counter() - t0, error=None)
    except Exception as exc:
        import traceback
        row = dict(replicate=replicate, matched_macro_f1_raw=None, matched_absent_f1_raw=None,
                   matched_complete=False, gap_macro_f1_raw=None,
                   elapsed_seconds=time.perf_counter() - t0, error=repr(exc),
                   traceback=traceback.format_exc(limit=12))
    rowf.write_text(json.dumps(row, indent=2, allow_nan=False, default=str), encoding='utf8')
    return row

    pool = raw[raw.strict_pass]
    names, _ = prune(data, pool, [fit], cfg, cap=10) if len(pool) else ([], None)
    f.write_text(json.dumps({'features': names}), encoding='utf8')
    return names


def summarize(out_root: Path, null_root: Path) -> None:
    rows = []
    for f in sorted(out_root.glob('null_*/row_k10.json')):
        rows.append(json.loads(f.read_text(encoding='utf8')))
    df = pd.DataFrame(rows)
    plan_rows = []
    for f in sorted(null_root.glob('null_*/row.json')):
        plan_rows.append(json.loads(f.read_text(encoding='utf8')))
    plan = pd.DataFrame(plan_rows).set_index('replicate')
    df = df.set_index('replicate').join(plan, rsuffix='_atlas')
    n = len(df)
    print('plans:', n)
    print('matched k10 complete:', int(df.matched_complete.sum()))
    comp = df[df.valid_complete_atlas.fillna(False)]
    print('complete atlas pairs:', len(comp))
    for label, sub in [('all (zero-filled)', df), ('complete pairs', comp)]:
        atlas_s = pd.to_numeric(sub.atlas_pipeline_score, errors='coerce').fillna(0)
        m_s = pd.to_numeric(sub.matched_macro_f1_raw, errors='coerce').fillna(0)
        print(f'{label}: n={len(sub)}  atlas_mean={atlas_s.mean():.4f}  matched_k10_mean={m_s.mean():.4f}  gap_mean={(atlas_s - m_s).mean():.4f}')
    gaps = comp.gap_macro_f1_raw.dropna()
    tail = int((gaps >= GAP_OBS_K10).sum()) + 1
    atlas_all = pd.to_numeric(df.atlas_pipeline_score, errors='coerce').fillna(0)
    matched_all = pd.to_numeric(df.matched_macro_f1_raw, errors='coerce').fillna(0)
    tail_all = int(((atlas_all - matched_all) >= GAP_OBS_K10).sum()) + 1
    print(f'gap tail vs {GAP_OBS_K10:.4f}: {tail}/{len(comp) + 1} (complete); all-attempts plus-one {tail_all}/{len(df) + 1}')
    df.reset_index(names='replicate').to_csv(out_root / 'full_pipeline_null_k10_rows.csv', index=False)


def identity_canary(out_root: Path, null_root: Path) -> None:
    canary_dir = null_root.parent / 'results_v1_fullnull_canary'
    canary_out = out_root.parent / 'results_v1_fullnull_k10_canary'
    canary_out.mkdir(parents=True, exist_ok=True)
    job = (0, {h: 0 for h in HIVES}, str(null_root.parent.parent), str(canary_dir), str(canary_out))
    row = plan_local_k10(job)
    ok = (row.get('matched_macro_f1_raw') is not None
          and np.isclose(row['matched_macro_f1_raw'], MATCHED_OBS_K10, atol=1e-9))
    print('k10 identity canary:', row.get('matched_macro_f1_raw'), 'expected', MATCHED_OBS_K10,
          '| CANARY', 'PASS' if ok else 'FAIL')
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--canary', action='store_true')
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parent
    null_root = here / NULL_DIR
    out_root = here / K10_DIR
    out_root.mkdir(parents=True, exist_ok=True)
    if args.canary:
        ok = identity_canary(out_root, null_root)
        raise SystemExit(0 if ok else 1)
    plans = pd.read_csv(root / PLAN_FILE)
    jobs = []
    for _, r in plans.iterrows():
        offsets = {h: int(r[f'shift_hive_{h}']) for h in HIVES}
        jobs.append((int(r['replicate']), offsets, str(root), str(null_root), str(out_root)))
    if args.summarize:
        summarize(out_root, null_root)
        return
    done = {int(f.name.split('_')[1]) for f in out_root.glob('null_*/row_k10.json')}
    todo = [j for j in jobs if j[0] not in done]
    print(f'{len(jobs)} plans, {len(done)} stored, {len(todo)} to run', flush=True)
    if not todo:
        summarize(out_root, null_root)
        return
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(plan_local_k10, j): j[0] for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            print(f'[{i}/{len(todo)}] rep {row["replicate"]}: matched={row.get("matched_macro_f1_raw")} '
                  f'gap={row.get("gap_macro_f1_raw")} err={row.get("error")} ({row.get("elapsed_seconds"):.0f}s)', flush=True)
    summarize(out_root, null_root)


if __name__ == '__main__':
    main()

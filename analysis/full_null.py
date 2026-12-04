"""Full-pipeline structured null for the revised analysis.

For each of the 49 coherent within-hive circular-shift plans already used in the
historical null (R2_2_full_pipeline_null_replicates.csv), this driver rebuilds
the ENTIRE revised pipeline: labels are rotated per hive, and all label-dependent
steps are regenerated from that shifted label sequence, including

  * the queen-present hourly climatologies fitted inside every inner-training
    and outer-training scope (Data.hourly),
  * the downstream rolling/lag/relative-change features,
  * strict pairwise screening (Mann-Whitney/BH, Cliff's delta, hive gate),
  * four-of-four consensus, train-only correlation pruning,
  * nested LR tuning/threshold selection and the matched per-fold selector,
  * held-out scoring under the shifted test labels.

The upstream checkpoint (acoustic summaries and causal indicators, which are
label-free) stays frozen; only the label-dependent part is regenerated per plan.
This is the experiment Reviewer 1 requested as the alternative to the
conditional/descriptive historical null.

Run (from this directory, with the pinned environment):

    python full_null.py --workers 8

Outputs go to analysis/results_v1_fullnull/ and can be summarized with
    python full_null.py --summarize
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from features import Data, path
from selection import Config, Experiment
from evaluation import run

HIVES = [1, 3, 4, 5]
PLAN_FILE = 'historical/R2_2_full_pipeline_null_replicates.csv'
OUT_DIR = 'results_v1_fullnull'
OUT_DIR_PILOT = 'results_v1_fullnull_pilot'


def shifted_frame(frame: pd.DataFrame, offsets: dict) -> pd.DataFrame:
    """Circular row rotation of each hive's time-ordered label sequence.

    Matches the historical policy: y_shift = np.roll(y_hive, offset).
    Class counts per hive are preserved by construction; verified below.
    """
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


def run_plan(job, pilot_parents=None, retry_failed=False) -> dict:
    replicate, offsets, source_root, out_root = job
    out = Path(out_root) / f'null_{replicate:02d}'
    row_file = out / 'row.json'
    if row_file.exists():
        cached = json.loads(row_file.read_text(encoding='utf8'))
        if cached.get('status') != 'error' or not retry_failed:
            return cached
    t0 = time.perf_counter()
    row = dict(replicate=int(replicate), **{f'shift_hive_{h}': int(offsets[h]) for h in HIVES})
    try:
        pristine = Data.load(source_root)
        data = Data(shifted_frame(pristine.frame, offsets), pristine.original_parents, source_hash=None)
        exp = Experiment(data, out, Config(), pilot_parents=pilot_parents)
        summary = run(exp, include_atlas=True)
        b = summary['branches']
        atlas = b.get('discovery_atlas', {})
        nested = b.get('nested_selector', {})
        pre = exp.out / 'atlas_preprune.csv'
        post = exp.out / 'atlas_features.json'
        n_pre = len(pd.read_csv(pre)) if pre.exists() else 0
        n_post = len(json.loads(post.read_text(encoding='utf8'))) if post.exists() else 0
        row.update(dict(
            n_4of4_preprune=n_pre,
            n_postprune=n_post,
            atlas_macro_f1_raw=atlas.get('macro_f1'),
            matched_macro_f1_raw=nested.get('macro_f1'),
            atlas_absent_f1_raw=atlas.get('absent_f1'),
            matched_absent_f1_raw=nested.get('absent_f1'),
            atlas_pipeline_score=float(atlas['macro_f1']) if atlas.get('complete') else 0.0,
            matched_pipeline_score=float(nested['macro_f1']) if nested.get('complete') else 0.0,
            valid_complete_atlas=bool(atlas.get('complete')),
            valid_complete_matched=bool(nested.get('complete')),
            status=summary.get('status'),
            pipeline_seconds=float(summary.get('seconds') or 0.0),
            error=None,
        ))
    except Exception as exc:  # keep the plan visible even on failure
        row.update(dict(status='error', error=repr(exc), pipeline_seconds=0.0,
                        traceback=traceback.format_exc(limit=8)))
    row['elapsed_seconds'] = time.perf_counter() - t0
    row_file.parent.mkdir(parents=True, exist_ok=True)
    row_file.write_text(json.dumps(row, indent=2, allow_nan=False, default=str), encoding='utf8')
    return row
def load_plans(root: Path) -> list:
    plan_csv = root / PLAN_FILE
    if not plan_csv.exists():
        raise FileNotFoundError(f'{plan_csv} missing; keep the historical plan table available')
    plans = pd.read_csv(plan_csv)
    jobs = []
    for _, r in plans.iterrows():
        offsets = {h: int(r[f'shift_hive_{h}']) for h in HIVES}
        jobs.append((int(r['replicate']), offsets, str(root), str(root / 'analysis' / OUT_DIR)))
    return jobs


def collect_rows(out_root: Path) -> list:
    rows = []
    for f in sorted(out_root.glob('null_*/row.json')):
        rows.append(json.loads(f.read_text(encoding='utf8')))
    return rows


def write_combined(out_root: Path, rows: list) -> None:
    cols = ['replicate'] + [f'shift_hive_{h}' for h in HIVES] + [
        'n_4of4_preprune', 'n_postprune', 'atlas_macro_f1_raw', 'matched_macro_f1_raw',
        'atlas_absent_f1_raw', 'matched_absent_f1_raw', 'atlas_pipeline_score',
        'matched_pipeline_score', 'valid_complete_atlas', 'valid_complete_matched',
        'status', 'pipeline_seconds', 'elapsed_seconds', 'error']
    pd.DataFrame(rows).reindex(columns=cols).to_csv(out_root / 'full_pipeline_null_replicates.csv', index=False)


# Observed references for the revised pipeline (reference_results/full/summary.json).
ATLAS_OBS = 0.7738350762502246
GAP_OBS = 0.2536845022048013


def summarize(out_root: Path) -> None:
    rows = collect_rows(out_root)
    if not rows:
        print('No replicate rows yet.')
        return
    df = pd.DataFrame(rows)
    for col in ['valid_complete_atlas', 'valid_complete_matched']:
        if col not in df.columns:
            df[col] = False
        df[col] = df[col].fillna(False)
    for col in ['atlas_pipeline_score', 'matched_pipeline_score', 'n_4of4_preprune', 'n_postprune']:
        if col not in df.columns:
            df[col] = np.nan
    df['atlas_pipeline_score'] = pd.to_numeric(df['atlas_pipeline_score'], errors='coerce')
    df['matched_pipeline_score'] = pd.to_numeric(df['matched_pipeline_score'], errors='coerce')
    n = len(df)
    complete = df[df['valid_complete_atlas']]
    print(f'Total plans: {n}, complete atlas pipelines: {len(complete)}, failures: {n - len(complete)}')
    for label, sub in [('all (zero-filled)', df), ('complete pairs only', complete)]:
        if not len(sub):
            continue
        m = sub[['atlas_pipeline_score', 'matched_pipeline_score']].mean(skipna=True)
        gap = sub['atlas_pipeline_score'] - sub['matched_pipeline_score']
        print(f'{label}: n={len(sub)}  atlas_mean={m["atlas_pipeline_score"]:.4f}  gap_mean={gap.mean():.4f}')
        if label.startswith('complete') and len(complete):
            a_tail = int((complete['atlas_pipeline_score'] >= ATLAS_OBS).sum()) + 1
            g_tail = int((complete['atlas_pipeline_score'] - complete['matched_pipeline_score'] >= GAP_OBS).sum()) + 1
            print(f'  plus-one upper tails vs observed atlas/gap: {a_tail}/{len(complete) + 1}  {g_tail}/{len(complete) + 1}')
    if len(df):
        print('Atlas size (preprune/postprune) mean: '
              f'{pd.to_numeric(df["n_4of4_preprune"], errors="coerce").mean():.1f} / '
              f'{pd.to_numeric(df["n_postprune"], errors="coerce").mean():.1f}')
    df.to_csv(out_root / 'full_pipeline_null_summary_tails.csv', index=False)


def _row_status(out_root, rep):
    f = out_root / f'null_{rep:02d}' / 'row.json'
    if not f.exists():
        return 'missing'
    return json.loads(f.read_text(encoding='utf8')).get('status')


def identity_canary(out_root, root):
    """Zero-shift plan must reproduce the published primary numbers exactly."""
    print('Identity canary: offsets = 0 for all hives. Results must equal reference_results/full.')
    job = (0, {h: 0 for h in HIVES}, str(root), str(out_root))
    row = run_plan(job)
    print(json.dumps(row, indent=2))
    ref = json.loads((root / 'reference_results/full/summary.json').read_text(encoding='utf8'))
    got = json.loads((out_root / 'null_00' / 'summary.json').read_text(encoding='utf8'))
    ref_b = ref['branches']
    got_b = got['branches']
    checks = [
        ('atlas macro-F1', ref_b['discovery_atlas']['macro_f1'], got_b['discovery_atlas'].get('macro_f1')),
        ('matched macro-F1', ref_b['nested_selector']['macro_f1'], got_b['nested_selector'].get('macro_f1')),
        ('gap', ref['descriptive_gap'], got.get('descriptive_gap')),
    ]
    ok = True
    for name, r, g in checks:
        good = g is not None and np.isclose(r, g, atol=1e-9, rtol=1e-12)
        ok &= good
        print(f'  {name}: ref={r}  canary={g}  {"OK" if good else "RAZLIKA!"}')
    print('CANARY:', 'PASS' if ok else 'FAIL')
    return ok


def audit(out_root, root):
    """Verify shifted labels were actually used in every stored prediction file."""
    pristine = Data.load(root)
    plans = pd.read_csv(root / PLAN_FILE).set_index('replicate')
    fr = pristine.frame.sort_values(['hive_number', 'dt'])
    base_labels = {h: fr.loc[fr.hive_number == h, 'queen_presence'].to_numpy(dtype=int) for h in HIVES}
    base_dt = {h: fr.loc[fr.hive_number == h, 'dt'].to_numpy() for h in HIVES}
    allok = True
    for rep_dir in sorted(out_root.glob('null_*')):
        rep = int(rep_dir.name.split('_')[1])
        if rep not in plans.index:
            print(rep_dir.name, 'skip (unknown replicate)')
            continue
        offs = {h: int(plans.loc[rep, f'shift_hive_{h}']) for h in HIVES}
        expect = {h: np.roll(base_labels[h], offs[h]) for h in HIVES}
        checked = 0
        bad = 0
        files = list(rep_dir.rglob('predictions.csv')) + list(rep_dir.rglob('inner_predictions.csv'))
        for f in files:
            df = pd.read_csv(f)
            if 'hive_number' not in df.columns or 'queen_presence' not in df.columns:
                continue
            for h in HIVES:
                sub = df[df.hive_number == h]
                if sub.empty:
                    continue
                times = pd.to_datetime(sub['dt']).to_numpy()
                idx = np.clip(np.searchsorted(base_dt[h], times), 0, len(base_dt[h]) - 1)
                match = np.array_equal(sub['queen_presence'].to_numpy(dtype=int), expect[h][idx])
                checked += 1
                bad += (not match)
        status = 'OK' if checked and bad == 0 else f'NEUSKLADJENO ({bad}/{checked})'
        allok &= (checked > 0 and bad == 0)
        print(f'null_{rep:02d}: {status}')
    print('AUDIT:', 'PASS' if allok else 'FAIL')



def main() -> None:
    ap = argparse.ArgumentParser(description='Full-pipeline label-shift null (revised pipeline).')
    ap.add_argument('--workers', type=int, default=12, help='parallel plans (12 physical cores / 64 GB RAM)')
    ap.add_argument('--limit', type=int, default=0, help='pilot subset of plans (0 = all 49)')
    ap.add_argument('--pilot-parents', type=int, default=None, help='sanity run: restrict each plan to N parents')
    ap.add_argument('--summarize', action='store_true', help='only rebuild the summary/tails from stored rows')
    ap.add_argument('--identity-canary', action='store_true', help='one zero-shift plan; must reproduce the published primary numbers')
    ap.add_argument('--audit', action='store_true', help='verify shifted labels were used in every stored prediction file')
    ap.add_argument('--retry-failed', action='store_true', help='re-run plans whose stored row has status=error')
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parent
    out_root = here / (OUT_DIR_PILOT if args.pilot_parents else OUT_DIR)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.identity_canary:
        canary_root = here / 'results_v1_fullnull_canary'
        canary_root.mkdir(parents=True, exist_ok=True)
        ok = identity_canary(canary_root, root)
        raise SystemExit(0 if ok else 1)
    if args.audit:
        audit(out_root, root)
        return
    jobs = load_plans(root)
    if args.pilot_parents:
        jobs = [(rep, off, src, str(out_root)) for rep, off, src, _ in jobs]
    if args.limit:
        jobs = jobs[: args.limit]
    if args.summarize:
        summarize(out_root)
        return
    done = {int(f.parent.name.split('_')[1]) for f in out_root.glob('null_*/row.json')}
    if args.retry_failed:
        done = {r for r in done if _row_status(out_root, r) not in ('error', 'missing')}
    todo = [j for j in jobs if j[0] not in done]
    print(f'Plans: {len(jobs)} total, {len(done)} already stored, {len(todo)} to run.', flush=True)
    if not todo:
        summarize(out_root)
        return
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(run_plan, j, args.pilot_parents, args.retry_failed): j[0] for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            results.append(row)
            print(f'[{i}/{len(todo)}] rep {row["replicate"]}: {row.get("status")} '
                  f'atlas={row.get("atlas_macro_f1_raw")} matched={row.get("matched_macro_f1_raw")} '
                  f'({row.get("elapsed_seconds"):.0f}s)', flush=True)
    rows = collect_rows(out_root)
    write_combined(out_root, rows)
    summarize(out_root)


if __name__ == '__main__':
    main()


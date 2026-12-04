
from __future__ import annotations

import os, re, json, time, hashlib, platform, warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix, roc_auc_score, average_precision_score,
    matthews_corrcoef,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight


# =============================================================================
# Files / reproducibility
# =============================================================================

def ensure_dirs(root: Path) -> dict:
    out = root / "paper_safe_consensus_atlas"
    dirs = {
        "OUT_DIR": out,
        "TABLE_DIR": out / "tables",
        "FIG_DIR": out / "figures",
        "FEATURE_DIR": out / "features",
        "PRED_DIR": out / "predictions",
        "LOG_DIR": out / "logs",
        "CKPT_DIR": out / "checkpoints",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def sha256_file(path: Path, block_size: int = 2**20) -> str:
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(block_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_info(path: Path) -> dict:
    p = Path(path)
    return {
        "path": str(p),
        "exists": p.exists(),
        "size_bytes": p.stat().st_size if p.exists() else None,
        "mtime": p.stat().st_mtime if p.exists() else None,
        "sha256": sha256_file(p) if p.exists() else None,
    }


def parse_test_hive_from_filename(path) -> Optional[int]:
    name = Path(path).name.lower()
    patterns = [
        r"loho[_\-]?fold[_\-]?test[_\-]?(\d+)",
        r"fold[_\-]?test[_\-]?(\d+)",
        r"test[_\-]?hive[_\-]?(\d+)",
        r"test[_\-]?(\d+)",
    ]
    for pat in patterns:
        m = re.search(pat, name)
        if m:
            return int(m.group(1))
    return None


def discover_cache_dir(root: Path, cache_dir=None) -> Path:
    if cache_dir is not None:
        p = Path(cache_dir)
        if not p.is_absolute():
            p = root / p
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    candidates = [
        root / "screen_cache_v3_strict_exclusion_no_l1_20260507",
        root / "screen_cache_v3_strict_exclusion_no_l1",
    ]
    for p in candidates:
        if p.exists():
            return p

    auto = sorted(root.glob("screen_cache_v3*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if auto:
        print("WARNING: Auto-selected cache directory:", auto[0])
        return auto[0]
    raise FileNotFoundError("Could not find screen_cache_v3* folder. Set CACHE_DIR manually.")


def find_rolling_folds(root: Path, manual_fold_files=None) -> List[Path]:
    if manual_fold_files is not None:
        files = [Path(p) if Path(p).is_absolute() else root / p for p in manual_fold_files]
        for p in files:
            if not p.exists():
                raise FileNotFoundError(p)
        return files

    files = sorted(root.glob("loho_fold_*_rolling.parquet"))
    if not files:
        raise FileNotFoundError(f"No loho_fold_*_rolling.parquet files found in {root}")

    by_hive = {}
    for fp in files:
        h = parse_test_hive_from_filename(fp)
        if h is None:
            continue
        if h not in by_hive or fp.stat().st_mtime > by_hive[h].stat().st_mtime:
            by_hive[h] = fp
    selected = [by_hive[h] for h in sorted(by_hive)]
    print("WARNING: Using auto-discovered latest rolling fold files. For final paper, prefer MANUAL_FOLD_FILES.")
    return selected


def find_rawscreen_files(root: Path, cache_dir: Path, manual_rawscreen_files=None) -> Dict[int, Path]:
    if manual_rawscreen_files is not None:
        out = {}
        for h, p in manual_rawscreen_files.items():
            fp = Path(p) if Path(p).is_absolute() else root / p
            if not fp.exists():
                raise FileNotFoundError(fp)
            out[int(h)] = fp
        return {h: out[h] for h in sorted(out)}

    files = []
    files.extend(cache_dir.glob("rawscreen__loho_fold_test_*rolling*.parquet"))
    files.extend(cache_dir.glob("rawscreen__loho_fold_test_*rolling*.csv"))
    files.extend(cache_dir.glob("*rawscreen*test*rolling*.parquet"))
    files.extend(cache_dir.glob("*rawscreen*test*rolling*.csv"))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No rawscreen files found in {cache_dir}")

    by_hive = {}
    for fp in files:
        h = parse_test_hive_from_filename(fp)
        if h is None:
            continue
        if h not in by_hive or fp.stat().st_mtime > by_hive[h].stat().st_mtime:
            by_hive[h] = fp
    print("WARNING: Using auto-discovered latest rawscreen files. For final paper, prefer MANUAL_RAWSCREEN_FILES.")
    return {h: by_hive[h] for h in sorted(by_hive)}


def read_stats_file(fp: Path) -> pd.DataFrame:
    fp = Path(fp)
    if fp.suffix.lower() == ".parquet":
        return pd.read_parquet(fp, engine="fastparquet")
    if fp.suffix.lower() == ".csv":
        return pd.read_csv(fp)
    raise ValueError(f"Unsupported stats file: {fp}")


def pick_first_existing(cols, candidates):
    cols = list(cols)
    low = {c.lower(): c for c in cols}
    for c in candidates:
        if c in cols:
            return c
        if c.lower() in low:
            return low[c.lower()]
    return None


def read_fold_only_needed_columns(
    fold_fp: Path,
    feature_cols: list,
    label_col: str,
    hive_col: str,
    split_col: str,
    time_col: str = "dt",
    extra_meta_cols: Optional[list] = None,
) -> pd.DataFrame:
    """Read a fold parquet selecting only needed columns.

    Strategy (tries each engine in order, falls through on failure):
      1. pyarrow (most memory-efficient for column subset reads of wide parquet files)
      2. fastparquet with full metadata + features
      3. fastparquet with required metadata only
      4. fastparquet row-group iteration (chunks the read; last resort against OOM)
    """
    import gc as _gc
    fold_fp = Path(fold_fp)
    feature_cols = list(dict.fromkeys([str(c) for c in feature_cols]))

    meta_cols = [label_col, hive_col, split_col, time_col]
    if extra_meta_cols:
        meta_cols += list(extra_meta_cols)
    use_cols = list(dict.fromkeys(meta_cols + feature_cols))

    print(f"\nReading fold: {fold_fp.name}")
    print(f"Requested columns: {len(use_cols)} = metadata + {len(feature_cols)} features")

    # --- try 1: pyarrow (preferred; lower memory overhead on column-subset reads) ---
    try:
        df = pd.read_parquet(fold_fp, columns=use_cols, engine="pyarrow")
        print("Loaded with pyarrow:", df.shape)
        _gc.collect()
        return df
    except Exception as e_pa:
        print("pyarrow read failed:", repr(e_pa))

    # --- try 2: fastparquet full metadata ---
    try:
        df = pd.read_parquet(fold_fp, columns=use_cols, engine="fastparquet")
        print("Loaded with fastparquet (full meta):", df.shape)
        _gc.collect()
        return df
    except Exception as e1:
        print("fastparquet full-meta read failed:", repr(e1))

    # --- try 3: fastparquet required metadata only ---
    required_meta = [label_col, hive_col, split_col]
    use_cols2 = list(dict.fromkeys(required_meta + feature_cols))
    try:
        df = pd.read_parquet(fold_fp, columns=use_cols2, engine="fastparquet")
        print("Loaded with fastparquet (required meta only):", df.shape)
        _gc.collect()
        return df
    except Exception as e2:
        print("fastparquet required-meta read failed:", repr(e2))

    # --- try 4: fastparquet row-group iteration ---
    try:
        import fastparquet as _fp
        pf = _fp.ParquetFile(str(fold_fp))
        chunks = []
        cols_to_read = use_cols2
        cols_existing = [c for c in cols_to_read if c in pf.columns]
        if not cols_existing:
            raise RuntimeError("No requested columns are present in the parquet file.")
        print(f"Falling back to row-group iteration; cols={len(cols_existing)} row_groups={len(pf.row_groups)}")
        for i, rg in enumerate(pf.iter_row_groups(columns=cols_existing)):
            chunks.append(rg)
            if (i + 1) % 5 == 0:
                _gc.collect()
        if not chunks:
            raise RuntimeError("No row groups read from parquet file.")
        df = pd.concat(chunks, ignore_index=True)
        del chunks
        _gc.collect()
        print("Loaded via row-group iteration:", df.shape)
        return df
    except Exception as e3:
        raise RuntimeError(
            f"Could not read selected columns from {fold_fp.name}. "
            f"pyarrow err: {repr(e_pa) if 'e_pa' in dir() else 'NA'}; "
            f"fastparquet err: {repr(e2)}; row-group err: {repr(e3)}"
        ) from e3


# =============================================================================
# Feature parsing
# =============================================================================

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10 ** (mel / 2595.0) - 1.0)

def mel_center_hz(idx, n_mels=40, fmin=60.0, fmax=2000.0):
    try:
        idx = int(idx)
    except Exception:
        return np.nan
    if idx < 0 or idx >= n_mels:
        return np.nan
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    centers = mel_to_hz(mels[1:-1])
    return float(centers[idx])

def band_label_from_hz(hz):
    if pd.isna(hz):
        return "unknown"
    hz = float(hz)
    if hz < 180:
        return "low_hum_60_180"
    if hz < 280:
        return "wingbeat_fundamental_180_280"
    if hz < 450:
        return "first_harmonic_280_450"
    if hz < 800:
        return "piping_resonance_450_800"
    if hz < 1200:
        return "upper_harmonic_800_1200"
    return "high_residual_1200_2000"

def parse_channel(feature):
    f = str(feature).lower()
    patterns = [
        (r"delta2[_\-]?(\d+)", "MFCC ΔΔ"),
        (r"delta[_\-]?(\d+)", "MFCC Δ"),
        (r"pcen[_\-]?(\d+)", "PCEN"),
        (r"logmel[_\-]?(\d+)", "Log-mel"),
        (r"log_mel[_\-]?(\d+)", "Log-mel"),
        (r"mfcc[_\-]?(\d+)", "MFCC"),
    ]
    for pat, fam in patterns:
        m = re.search(pat, f)
        if m:
            idx = int(m.group(1))
            hz = mel_center_hz(idx) if fam in ["PCEN", "Log-mel"] else np.nan
            return fam, idx, hz, band_label_from_hz(hz)
    if "zcr" in f or "zero_cross" in f:
        return "ZCR", np.nan, np.nan, "broadband"
    if "rms" in f or "energy" in f:
        return "Energy/RMS", np.nan, np.nan, "broadband"
    if "flux" in f:
        return "Spectral flux", np.nan, np.nan, "broadband"
    if any(x in f for x in ["centroid", "bandwidth", "rolloff", "flatness", "contrast"]):
        return "Spectral shape", np.nan, np.nan, "broadband"
    return "Other", np.nan, np.nan, "unknown"

def parse_indicator(feature):
    f = str(feature).lower()
    if "macd_hist" in f or "macdhist" in f:
        return "MACD_Hist"
    if "macd_signal" in f or "macdsignal" in f:
        return "MACD_Signal"
    if "macd" in f:
        return "MACD"
    if "rsi" in f:
        return "RSI"
    if "rolling" in f:
        return "Rolling"
    if "zscore" in f or "z_score" in f:
        return "ZScore"
    if "lag" in f:
        return "Lag"
    if "ewm" in f or "ema" in f:
        return "EWMA"
    if "deseas" in f:
        return "DeseasonalizedBase"
    return "Base"

def parse_window(feature):
    f = str(feature).lower()
    for w in ["6h", "12h", "24h"]:
        if w in f:
            return w
    return "none"

def parse_statistic(feature):
    f = str(feature).lower()
    stats = [
        "median", "mean", "std", "iqr", "min", "max",
        "p10", "p25", "p75", "p90",
        "skew", "kurt", "entropy", "slope", "trend",
        "autocorr", "cv", "monotonicity", "range"
    ]
    for s in stats:
        if re.search(rf"(^|_){s}($|_)", f):
            return s
    return "unknown"

def add_feature_tokens(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "feature" not in out.columns:
        raise ValueError("Expected 'feature' column.")
    parsed = out["feature"].map(parse_channel)
    out["family"] = parsed.map(lambda x: x[0])
    out["channel_index"] = parsed.map(lambda x: x[1])
    out["center_hz"] = parsed.map(lambda x: x[2])
    out["band"] = parsed.map(lambda x: x[3])
    out["indicator"] = out["feature"].map(parse_indicator)
    out["window"] = out["feature"].map(parse_window)
    out["statistic"] = out["feature"].map(parse_statistic)
    out["is_deseasonalized"] = out["feature"].str.lower().str.contains("deseas", regex=False)
    out["deseas_token"] = np.where(out["is_deseasonalized"], "deseas", "raw")
    out["is_temporal"] = (
        out["indicator"].ne("Base") |
        out["window"].ne("none") |
        out["feature"].str.lower().str.contains("rolling|macd|rsi|lag|zscore|ewm|ema", regex=True)
    )
    out["group_family_indicator"] = out["family"].astype(str) + "|" + out["indicator"].astype(str)
    out["group_family_band_indicator"] = out["family"].astype(str) + "|" + out["band"].astype(str) + "|" + out["indicator"].astype(str)
    out["archetype_core"] = (
        out["family"].astype(str) + "|" +
        out["band"].astype(str) + "|" +
        out["indicator"].astype(str) + "|" +
        out["deseas_token"].astype(str)
    )
    return out

def biological_interpretation(row):
    fam = row.get("family", "Unknown")
    band = row.get("band", "unknown")
    ind = row.get("indicator", "Base")
    win = row.get("window", "none")
    stat = row.get("statistic", "unknown")
    deseas = row.get("deseas_token", "raw")
    parts = [f"{fam} descriptor"]
    if band != "unknown":
        parts.append(f"{band.replace('_', ' ')} region")
    if ind != "Base":
        parts.append(f"{ind} temporal dynamics")
    if win != "none":
        parts.append(f"{win} horizon")
    if stat != "unknown":
        parts.append(f"{stat} summary")
    if deseas == "deseas":
        parts.append("hourly-deseasonalized")
    return "; ".join(parts)


# =============================================================================
# Rawscreen aggregation / consensus atlas
# =============================================================================

def first_existing(df, candidates):
    return pick_first_existing(df.columns, candidates)

def aggregate_rawscreen_to_feature_level(
    raw_df: pd.DataFrame,
    test_hive=None,
    delta_thr=0.474,
    hive_delta_mean_max=0.147,
    hive_delta_max_max=0.147,
    fdr_q_max=0.05,
    verbose=True,
) -> pd.DataFrame:
    df = raw_df.copy()
    if "feature" not in df.columns:
        alt = first_existing(df, ["feature_name", "descriptor", "column", "col"])
        if alt is None:
            raise ValueError("No feature column found in rawscreen.")
        df = df.rename(columns={alt: "feature"})
    df["feature"] = df["feature"].astype(str)

    pass_col = first_existing(df, ["strict_pass", "passes_strict", "screen_pass", "passed_screening", "inner_pass", "pass", "row_pass"])
    abs_delta_col = first_existing(df, ["abs_delta", "abs_delta_class", "class_abs_delta", "abs_cliffs_delta", "delta_abs", "class_delta_abs", "abs_delta_min", "delta_abs_min", "class_abs_delta_min", "min_abs_delta"])
    signed_delta_col = first_existing(df, ["delta", "class_delta", "cliffs_delta", "cliff_delta", "cliffs_delta_class", "signed_delta"])
    q_col = first_existing(df, ["q", "q_value", "p_adj", "p_adj_fdr", "fdr_p", "p_fdr", "q_fdr"])
    hive_mean_col = first_existing(df, ["hive_delta_mean", "mean_hive_delta", "hive_abs_delta_mean", "mean_abs_hive_delta"])
    hive_max_col = first_existing(df, ["hive_delta_max", "max_hive_delta", "hive_abs_delta_max", "max_abs_hive_delta"])
    direction_col = first_existing(df, ["direction_consistent", "same_direction", "class_direction_consistent", "sign_consistent"])

    if verbose:
        print("Detected rawscreen columns:", {
            "pass_col": pass_col, "abs_delta_col": abs_delta_col,
            "signed_delta_col": signed_delta_col, "q_col": q_col,
            "hive_mean_col": hive_mean_col, "hive_max_col": hive_max_col,
            "direction_col": direction_col,
        })

    if pass_col is not None:
        df["_row_pass"] = df[pass_col].fillna(False).astype(bool)
    else:
        row_ok = pd.Series(True, index=df.index)
        if abs_delta_col is not None:
            row_ok &= df[abs_delta_col].fillna(0) >= delta_thr
        if q_col is not None:
            row_ok &= df[q_col].fillna(1.0) <= fdr_q_max
        if hive_mean_col is not None:
            row_ok &= df[hive_mean_col].fillna(np.inf) <= hive_delta_mean_max
        if hive_max_col is not None:
            row_ok &= df[hive_max_col].fillna(np.inf) <= hive_delta_max_max
        if direction_col is not None:
            row_ok &= df[direction_col].fillna(False).astype(bool)
        df["_row_pass"] = row_ok.astype(bool)

    agg = {"_row_pass": ["sum", "count"]}
    if abs_delta_col is not None:
        agg[abs_delta_col] = ["min", "mean", "max"]
    if signed_delta_col is not None:
        agg[signed_delta_col] = ["min", "mean", "max"]
    if hive_mean_col is not None:
        agg[hive_mean_col] = ["mean", "max", "min"]
    if hive_max_col is not None:
        agg[hive_max_col] = ["max", "mean", "min"]
    if q_col is not None:
        agg[q_col] = ["max", "mean", "min"]
    if direction_col is not None:
        agg[direction_col] = ["min"]

    feat = df.groupby("feature", sort=False).agg(agg)
    feat.columns = ["_".join(map(str, c)).strip("_") for c in feat.columns.to_flat_index()]
    feat = feat.reset_index()

    row_pass_sum_col = "_row_pass_sum" if "_row_pass_sum" in feat.columns else "row_pass_sum"
    row_pass_count_col = "_row_pass_count" if "_row_pass_count" in feat.columns else "row_pass_count"

    feat["inner_pass_count"] = feat[row_pass_sum_col].astype(int)
    feat["inner_n_folds"] = feat[row_pass_count_col].astype(int)
    feat["inner_pass_rate"] = feat["inner_pass_count"] / feat["inner_n_folds"].replace(0, np.nan)
    feat["strict_pass_all_inner"] = feat["inner_pass_count"] == feat["inner_n_folds"]

    if abs_delta_col is not None:
        feat["abs_delta_min"] = feat[f"{abs_delta_col}_min"]
        feat["abs_delta_mean"] = feat[f"{abs_delta_col}_mean"]
        feat["abs_delta_max"] = feat[f"{abs_delta_col}_max"]
    elif signed_delta_col is not None:
        feat["abs_delta_min"] = np.minimum(feat[f"{signed_delta_col}_min"].abs(), feat[f"{signed_delta_col}_max"].abs())
        feat["abs_delta_mean"] = feat[f"{signed_delta_col}_mean"].abs()
        feat["abs_delta_max"] = np.maximum(feat[f"{signed_delta_col}_min"].abs(), feat[f"{signed_delta_col}_max"].abs())
    else:
        feat["abs_delta_min"] = np.nan
        feat["abs_delta_mean"] = np.nan
        feat["abs_delta_max"] = np.nan

    feat["hive_delta_mean"] = feat[f"{hive_mean_col}_mean"] if hive_mean_col is not None else 0.0
    feat["hive_delta_max"] = feat[f"{hive_max_col}_max"] if hive_max_col is not None else 0.0
    feat["q_max"] = feat[f"{q_col}_max"] if q_col is not None else np.nan

    if signed_delta_col is not None:
        smin = feat[f"{signed_delta_col}_min"]
        smax = feat[f"{signed_delta_col}_max"]
        feat["direction_consistent"] = ((smin > 0) & (smax > 0)) | ((smin < 0) & (smax < 0))
        feat["direction_mean"] = feat[f"{signed_delta_col}_mean"]
    elif direction_col is not None and f"{direction_col}_min" in feat.columns:
        feat["direction_consistent"] = feat[f"{direction_col}_min"].fillna(False).astype(bool)
        feat["direction_mean"] = np.nan
    else:
        feat["direction_consistent"] = True
        feat["direction_mean"] = np.nan

    feat["strict_pass"] = (
        feat["strict_pass_all_inner"].astype(bool)
        & (feat["abs_delta_min"].fillna(0) >= delta_thr)
        & (feat["hive_delta_mean"].fillna(np.inf) <= hive_delta_mean_max)
        & (feat["hive_delta_max"].fillna(np.inf) <= hive_delta_max_max)
        & (feat["direction_consistent"].fillna(False).astype(bool))
    )

    feat["local_screening_margin"] = (
        feat["abs_delta_min"].fillna(0) - feat["hive_delta_mean"].fillna(0) - feat["hive_delta_max"].fillna(0)
    )
    if test_hive is not None:
        feat["test_hive"] = test_hive
    return add_feature_tokens(feat)


def build_consensus_table_fast(stats_by_hive: dict, consensus_required_folds=4) -> pd.DataFrame:
    hives = sorted(stats_by_hive.keys())
    keep_cols = [
        "feature", "strict_pass", "abs_delta_min", "abs_delta_mean",
        "hive_delta_mean", "hive_delta_max", "q_max",
        "direction_mean", "local_screening_margin",
    ]
    long_parts = []
    print("Building long fold-feature table...")
    for h in hives:
        df = stats_by_hive[h].copy()
        missing = [c for c in keep_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in stats_by_hive[{h}]: {missing}")
        part = df[keep_cols].copy()
        part["fold"] = int(h)
        part["available"] = True
        part["feature"] = part["feature"].astype(str)
        part["strict_pass"] = part["strict_pass"].fillna(False).astype(bool)
        part = (
            part.groupby(["feature", "fold"], as_index=False)
            .agg(
                strict_pass=("strict_pass", "max"),
                abs_delta_min=("abs_delta_min", "min"),
                abs_delta_mean=("abs_delta_mean", "mean"),
                hive_delta_mean=("hive_delta_mean", "mean"),
                hive_delta_max=("hive_delta_max", "max"),
                q_max=("q_max", "max"),
                direction_mean=("direction_mean", "mean"),
                local_screening_margin=("local_screening_margin", "min"),
                available=("available", "max"),
            )
        )
        long_parts.append(part)
        print(f"  fold/test hive {h}: {len(part):,} feature rows")

    long = pd.concat(long_parts, ignore_index=True)
    print(f"Long table: {long.shape[0]:,} rows | {long['feature'].nunique():,} unique features")

    summary = (
        long.groupby("feature", sort=False)
        .agg(
            available_count=("fold", "nunique"),
            pass_count=("strict_pass", "sum"),
            abs_delta_min_worst=("abs_delta_min", "min"),
            abs_delta_min_mean=("abs_delta_min", "mean"),
            abs_delta_mean_mean=("abs_delta_mean", "mean"),
            hive_delta_mean_mean=("hive_delta_mean", "mean"),
            hive_delta_max_worst=("hive_delta_max", "max"),
            q_max_worst=("q_max", "max"),
            local_screening_margin_worst=("local_screening_margin", "min"),
            local_screening_margin_mean=("local_screening_margin", "mean"),
        )
        .reset_index()
    )

    dir_tmp = long[["feature", "direction_mean"]].copy()
    dir_tmp["direction_sign_tmp"] = np.sign(dir_tmp["direction_mean"])
    dir_tmp.loc[dir_tmp["direction_mean"].isna() | (dir_tmp["direction_mean"] == 0), "direction_sign_tmp"] = np.nan
    dir_nonnull = dir_tmp.dropna(subset=["direction_sign_tmp"])
    if len(dir_nonnull) > 0:
        dir_agg = (
            dir_nonnull.groupby("feature", sort=False)["direction_sign_tmp"]
            .agg(direction_sign_min="min", direction_sign_max="max")
            .reset_index()
        )
        dir_agg["direction_sign_consensus"] = dir_agg["direction_sign_min"] == dir_agg["direction_sign_max"]
        dir_agg["direction_sign"] = dir_agg["direction_sign_min"]
        dir_agg = dir_agg[["feature", "direction_sign_consensus", "direction_sign"]]
    else:
        dir_agg = pd.DataFrame(columns=["feature", "direction_sign_consensus", "direction_sign"])

    summary = summary.merge(dir_agg, on="feature", how="left")
    summary["direction_sign_consensus"] = summary["direction_sign_consensus"].fillna(True).astype(bool)

    wide_value_cols = [
        "available", "strict_pass", "abs_delta_min", "abs_delta_mean",
        "hive_delta_mean", "hive_delta_max", "q_max",
        "direction_mean", "local_screening_margin",
    ]
    wide = long.pivot(index="feature", columns="fold", values=wide_value_cols)
    wide.columns = [f"fold_{int(fold)}_{metric}" for metric, fold in wide.columns]
    wide = wide.reset_index()

    out = summary.merge(wide, on="feature", how="left")
    for h in hives:
        for bcol in [f"fold_{h}_available", f"fold_{h}_strict_pass"]:
            if bcol not in out.columns:
                out[bcol] = False
            out[bcol] = out[bcol].fillna(False).astype(bool)

    out = add_feature_tokens(out)
    out["main_4of4_consensus"] = (
        (out["pass_count"] >= consensus_required_folds)
        & (out["available_count"] >= consensus_required_folds)
        & (out["direction_sign_consensus"].astype(bool))
    )

    out["rank_fold_support"] = out["pass_count"]
    out["rank_direction_consistency"] = out["direction_sign_consensus"].astype(int)
    out["rank_class_effect_worst"] = out["abs_delta_min_worst"]
    out["rank_class_effect_mean"] = out["abs_delta_min_mean"]
    out["rank_hive_dependence_worst_negative"] = -out["hive_delta_max_worst"]
    out["rank_hive_dependence_mean_negative"] = -out["hive_delta_mean_mean"]
    out["rank_margin_worst"] = out["local_screening_margin_worst"]

    sort_cols = [
        "main_4of4_consensus", "rank_fold_support", "rank_direction_consistency",
        "rank_class_effect_worst", "rank_class_effect_mean",
        "rank_hive_dependence_worst_negative", "rank_hive_dependence_mean_negative",
        "rank_margin_worst",
    ]
    out = out.sort_values(sort_cols, ascending=[False] * len(sort_cols)).reset_index(drop=True)
    out["lexicographic_rank"] = np.arange(1, len(out) + 1)
    return out


def compute_median_train_spearman(fold_files, features, label_col, hive_col, split_col, time_col="dt", max_rows_per_fold=None, seed=42):
    corr_mats = []
    for fold_fp in fold_files:
        test_hive = parse_test_hive_from_filename(fold_fp)
        df = read_fold_only_needed_columns(fold_fp, features, label_col, hive_col, split_col, time_col)
        split_str = df[split_col].astype(str).str.lower()
        train_mask = split_str.str.contains("train")
        if train_mask.sum() == 0:
            train_mask = df[hive_col].astype(str) != str(test_hive)

        available = [f for f in features if f in df.columns]
        X = df.loc[train_mask, available].replace([np.inf, -np.inf], np.nan)
        if max_rows_per_fold is not None and len(X) > max_rows_per_fold:
            X = X.sample(max_rows_per_fold, random_state=seed)
        X = X.fillna(X.median(numeric_only=True))
        corr_mats.append(X.corr(method="spearman").abs())

    all_feats = sorted(set().union(*[set(c.index) for c in corr_mats]))
    arrs = [c.reindex(index=all_feats, columns=all_feats).values for c in corr_mats]
    med = np.nanmedian(np.stack(arrs, axis=0), axis=0)
    return pd.DataFrame(med, index=all_feats, columns=all_feats)


def prune_representatives_lexicographic(atlas, corr, threshold=0.90):
    ranked = atlas.sort_values(
        [
            "rank_class_effect_worst", "rank_class_effect_mean",
            "rank_hive_dependence_worst_negative", "rank_hive_dependence_mean_negative",
            "rank_margin_worst",
        ],
        ascending=[False, False, False, False, False]
    ).copy()

    kept, drops = [], []
    for _, row in ranked.iterrows():
        f = row["feature"]
        drop, reason = False, None
        for k in kept:
            if f in corr.index and k in corr.columns:
                c = corr.loc[f, k]
                if pd.notna(c) and c >= threshold:
                    drop, reason = True, (k, float(c))
                    break
        if drop:
            drops.append({"feature": f, "dropped_due_to": reason[0], "median_train_abs_spearman": reason[1], "corr_threshold": threshold})
        else:
            kept.append(f)

    pruned = atlas[atlas["feature"].isin(kept)].copy()
    pruned = pruned.sort_values(
        [
            "rank_class_effect_worst", "rank_class_effect_mean",
            "rank_hive_dependence_worst_negative", "rank_hive_dependence_mean_negative",
            "rank_margin_worst",
        ],
        ascending=[False, False, False, False, False]
    ).reset_index(drop=True)
    pruned["representative_rank"] = np.arange(1, len(pruned) + 1)
    pruned["representative_selected"] = True
    if len(pruned) > 0:
        pruned["biological_interpretation"] = pruned.apply(biological_interpretation, axis=1)
    return pruned, pd.DataFrame(drops)


# =============================================================================
# Modeling
# =============================================================================

def make_model(model_name, params=None, seed=42, n_jobs=1):
    params = params or {}
    if model_name == "LR":
        C = params.get("C", 1.0)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=C, max_iter=3000, class_weight="balanced",
                solver="lbfgs", n_jobs=n_jobs, random_state=seed
            ))
        ])
    if model_name == "RF":
        cfg = dict(
            n_estimators=500, min_samples_leaf=3, max_depth=None,
            max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=n_jobs, random_state=seed
        )
        cfg.update(params)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(**cfg))
        ])
    if model_name == "MLP":
        cfg = dict(
            hidden_layer_sizes=(32,), alpha=1e-3, learning_rate_init=1e-3,
            max_iter=600, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=30, random_state=seed
        )
        cfg.update(params)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(**cfg))
        ])
    raise ValueError(model_name)


def fit_pipeline(pipe, X, y, model_name):
    if model_name == "MLP":
        sw = compute_sample_weight(class_weight="balanced", y=y)
        try:
            pipe.fit(X, y, clf__sample_weight=sw)
        except TypeError as e:
            if "sample_weight" in str(e):
                if not getattr(fit_pipeline, "_mlp_weight_warning_printed", False):
                    print("WARNING: sklearn MLPClassifier does not accept sample_weight; falling back to unweighted MLP.")
                    fit_pipeline._mlp_weight_warning_printed = True
                pipe.fit(X, y)
            else:
                raise
    else:
        pipe.fit(X, y)
    return pipe


def compute_metrics(y_true, y_pred, prob_present=None):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "absent_f1": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "present_f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "absent_precision": precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        "absent_recall": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "present_precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "present_recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred)) > 1 else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": int(len(y_true)), "n_absent": int((y_true == 0).sum()), "n_present": int((y_true == 1).sum()),
    }
    if prob_present is not None:
        prob_present = np.asarray(prob_present).astype(float)
        try:
            out["roc_auc_present"] = roc_auc_score(y_true, prob_present)
        except Exception:
            out["roc_auc_present"] = np.nan
        try:
            out["pr_auc_present"] = average_precision_score(y_true, prob_present)
        except Exception:
            out["pr_auc_present"] = np.nan
        try:
            out["pr_auc_absent"] = average_precision_score(1 - y_true, 1 - prob_present)
        except Exception:
            out["pr_auc_absent"] = np.nan
    else:
        out["roc_auc_present"] = np.nan
        out["pr_auc_present"] = np.nan
        out["pr_auc_absent"] = np.nan
    return out


def threshold_metrics(y_true, prob_present, threshold):
    y_pred = (np.asarray(prob_present) >= threshold).astype(int)
    m = compute_metrics(y_true, y_pred, prob_present)
    m["threshold"] = float(threshold)
    return m, y_pred


def threshold_objective(m):
    return float(m["macro_f1"] + 0.25 * m["absent_f1"] + 0.10 * m["mcc"])


def choose_threshold(y_true, prob_present, groups=None, mode="mean", threshold_grid=None):
    threshold_grid = threshold_grid if threshold_grid is not None else np.round(np.arange(0.01, 0.995, 0.005), 3)
    y_true = np.asarray(y_true).astype(int)
    prob_present = np.asarray(prob_present).astype(float)
    mask = np.isfinite(prob_present)
    if mask.sum() == 0 or len(np.unique(y_true[mask])) < 2:
        return 0.5, pd.DataFrame()

    yt, pr = y_true[mask], prob_present[mask]
    gr = np.asarray(groups)[mask] if groups is not None else None
    rows = []
    for th in threshold_grid:
        m, _ = threshold_metrics(yt, pr, th)
        mean_score = threshold_objective(m)
        min_group_score = np.nan
        if gr is not None:
            scores = []
            for g in np.unique(gr):
                gm = gr == g
                mg, _ = threshold_metrics(yt[gm], pr[gm], th)
                scores.append(threshold_objective(mg))
            if scores:
                min_group_score = float(np.min(scores))
        rows.append({
            "threshold": float(th), "macro_f1": m["macro_f1"], "absent_f1": m["absent_f1"],
            "mcc": m["mcc"], "mean_score": mean_score, "min_group_score": min_group_score,
        })
    curve = pd.DataFrame(rows)
    if mode == "minimax" and curve["min_group_score"].notna().any():
        best = curve.sort_values(["min_group_score", "mean_score", "macro_f1"], ascending=False).iloc[0]
    else:
        best = curve.sort_values(["mean_score", "macro_f1", "absent_f1"], ascending=False).iloc[0]
    return float(best["threshold"]), curve


def prior_match_threshold(y_true, prob_present):
    y_true = np.asarray(y_true).astype(int)
    prob_present = np.asarray(prob_present).astype(float)
    pos_rate = float(np.mean(y_true == 1))
    return float(np.clip(np.quantile(prob_present, 1 - pos_rate), 0.01, 0.99))


def param_grid_for_model(model_name, config):
    if not config.get("ENABLE_HYPERPARAMETER_TUNING", True):
        return [{}]
    if model_name == "LR":
        return [{"C": c} for c in config.get("LR_C_GRID", [1.0])]
    if model_name == "MLP":
        return [
            {"alpha": a, "hidden_layer_sizes": h}
            for a in config.get("MLP_ALPHA_GRID", [1e-3])
            for h in config.get("MLP_HIDDEN_GRID", [(32,)])
        ]
    # RF kept fixed by default to avoid huge runtime.
    return [{}]


def inner_oof_predict_with_params(features, X_train, y_train, groups_train, model_name, params, config, y_train_override=None):
    features = list(features)
    X = X_train[features]
    y = np.asarray(y_train if y_train_override is None else y_train_override).astype(int)
    groups = np.asarray(groups_train)
    oof = np.full(len(y), np.nan)
    logo = LeaveOneGroupOut()
    for tr_idx, va_idx in logo.split(X, y, groups):
        if len(np.unique(y[tr_idx])) < 2:
            continue
        pipe = make_model(model_name, params=params, seed=config.get("SEED", 42), n_jobs=config.get("N_JOBS", 1))
        pipe = fit_pipeline(pipe, X.iloc[tr_idx], y[tr_idx], model_name)
        oof[va_idx] = pipe.predict_proba(X.iloc[va_idx])[:, 1]
    return oof


def tune_model_inner_oof(features, X_train, y_train, groups_train, model_name, config):
    best = None
    rows = []
    for params in param_grid_for_model(model_name, config):
        oof = inner_oof_predict_with_params(features, X_train, y_train, groups_train, model_name, params, config)
        th, _ = choose_threshold(y_train, oof, groups_train, mode="minimax", threshold_grid=config.get("THRESHOLD_GRID"))
        m, _ = threshold_metrics(y_train, oof, th)
        score = threshold_objective(m)
        row = {"model": model_name, "params": json.dumps(params), "inner_threshold": th, "inner_score": score, **m}
        rows.append(row)
        if best is None or score > best["inner_score"]:
            best = {"params": params, "oof": oof, "inner_threshold": th, "inner_score": score, "metrics": m}
    return best, pd.DataFrame(rows)


def fit_predict_test(features, X_train, y_train, X_test, model_name, params, config, y_train_override=None):
    y = np.asarray(y_train if y_train_override is None else y_train_override).astype(int)
    pipe = make_model(model_name, params=params, seed=config.get("SEED", 42), n_jobs=config.get("N_JOBS", 1))
    pipe = fit_pipeline(pipe, X_train[features], y, model_name)
    return pipe.predict_proba(X_test[features])[:, 1]


def summarize_metrics(df):
    if df.empty:
        return pd.DataFrame()
    return (
        df.groupby(["feature_set", "model", "threshold_mode"])
        .agg(
            n_folds=("test_hive", "nunique"),
            n_features_mean=("n_features", "mean"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            absent_f1_mean=("absent_f1", "mean"),
            absent_f1_std=("absent_f1", "std"),
            present_f1_mean=("present_f1", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            mcc_mean=("mcc", "mean"),
            roc_auc_present_mean=("roc_auc_present", "mean"),
            pr_auc_absent_mean=("pr_auc_absent", "mean"),
            tn_sum=("tn", "sum"),
            fp_sum=("fp", "sum"),
            fn_sum=("fn", "sum"),
            tp_sum=("tp", "sum"),
        )
        .reset_index()
        .sort_values(["macro_f1_mean", "absent_f1_mean", "mcc_mean"], ascending=False)
    )


def evaluate_feature_set(
    feature_set_name, features, fold_files, config, models_to_run=None,
    save_predictions=True, extra_meta_cols=None, y_train_override_fn=None,
):
    models_to_run = models_to_run or config.get("MODELS_TO_RUN", ["LR"])
    label_col, hive_col, split_col, time_col = config["LABEL_COL"], config["HIVE_COL"], config["SPLIT_COL"], config.get("TIME_COL", "dt")
    threshold_modes = config.get("THRESHOLD_MODES", ["fixed_0.5", "opt_oof_mean", "opt_oof_minimax", "prior_match"])
    features = list(dict.fromkeys(features))
    all_metrics, all_preds, all_curves, all_tuning = [], [], [], []

    for fold_fp in fold_files:
        test_hive = parse_test_hive_from_filename(fold_fp)
        df = read_fold_only_needed_columns(fold_fp, features, label_col, hive_col, split_col, time_col, extra_meta_cols=extra_meta_cols)
        loaded = [f for f in features if f in df.columns]
        split_str = df[split_col].astype(str).str.lower()
        train_mask = split_str.str.contains("train")
        test_mask = split_str.str.contains("test")
        if test_mask.sum() == 0:
            test_mask = df[hive_col].astype(str) == str(test_hive)
            train_mask = ~test_mask

        y_train = df.loc[train_mask, label_col].astype(int).values
        y_test = df.loc[test_mask, label_col].astype(int).values
        groups_train = df.loc[train_mask, hive_col].values
        X_train = df.loc[train_mask, loaded].replace([np.inf, -np.inf], np.nan)
        X_test = df.loc[test_mask, loaded].replace([np.inf, -np.inf], np.nan)

        base_pred = pd.DataFrame({
            "feature_set": feature_set_name, "source_fold_file": Path(fold_fp).name,
            "test_hive": test_hive, "row_index": df.loc[test_mask].index.values,
            "hive": df.loc[test_mask, hive_col].values, "y_true": y_test,
        })
        if time_col in df.columns:
            base_pred[time_col] = df.loc[test_mask, time_col].values
        rec_col = pick_first_existing(df.columns, config.get("RECORDING_ID_CANDIDATES", []))
        if rec_col is not None:
            base_pred["recording_id"] = df.loc[test_mask, rec_col].astype(str).values

        for model_name in models_to_run:
            print(f"\nEvaluating {feature_set_name} | hive {test_hive} | {model_name} | n_features={len(loaded)}")
            best, tune_df = tune_model_inner_oof(loaded, X_train, y_train, groups_train, model_name, config)
            tune_df["feature_set"] = feature_set_name
            tune_df["test_hive"] = test_hive
            all_tuning.append(tune_df)
            params = best["params"]
            oof = best["oof"]

            y_override = y_train_override_fn(y_train) if y_train_override_fn is not None else None
            if y_override is not None:
                # For permutation controls: tune threshold on OOF trained with shuffled labels.
                oof = inner_oof_predict_with_params(loaded, X_train, y_train, groups_train, model_name, params, config, y_train_override=y_override)
                prob_test = fit_predict_test(loaded, X_train, y_train, X_test, model_name, params, config, y_train_override=y_override)
            else:
                prob_test = fit_predict_test(loaded, X_train, y_train, X_test, model_name, params, config)

            th_mean, curve_mean = choose_threshold(y_train, oof, groups_train, mode="mean", threshold_grid=config.get("THRESHOLD_GRID"))
            th_minimax, curve_minimax = choose_threshold(y_train, oof, groups_train, mode="minimax", threshold_grid=config.get("THRESHOLD_GRID"))
            th_prior = prior_match_threshold(y_train, oof)
            for curve, obj in [(curve_mean, "mean"), (curve_minimax, "minimax")]:
                if not curve.empty:
                    c = curve.copy()
                    c["feature_set"] = feature_set_name
                    c["test_hive"] = test_hive
                    c["model"] = model_name
                    c["objective"] = obj
                    all_curves.append(c)

            thresholds = {"fixed_0.5": 0.5, "opt_oof_mean": th_mean, "opt_oof_minimax": th_minimax, "prior_match": th_prior}
            for th_mode in threshold_modes:
                th = thresholds[th_mode]
                m, y_pred = threshold_metrics(y_test, prob_test, th)
                m.update({
                    "feature_set": feature_set_name, "test_hive": test_hive,
                    "source_fold_file": Path(fold_fp).name, "model": model_name,
                    "threshold_mode": th_mode, "n_features": len(loaded),
                    "threshold": th, "best_params": json.dumps(params),
                })
                all_metrics.append(m)
                if save_predictions:
                    p = base_pred.copy()
                    p["model"] = model_name
                    p["threshold_mode"] = th_mode
                    p["threshold"] = th
                    p["prob_present"] = prob_test
                    p["prob_absent"] = 1 - prob_test
                    p["y_pred"] = y_pred
                    p["best_params"] = json.dumps(params)
                    all_preds.append(p)
                print(f"  {th_mode:15s} | macroF1={m['macro_f1']:.4f} | absentF1={m['absent_f1']:.4f} | AUC={m['roc_auc_present']:.4f}")

    return (
        pd.DataFrame(all_metrics),
        pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame(),
        pd.concat(all_curves, ignore_index=True) if all_curves else pd.DataFrame(),
        pd.concat(all_tuning, ignore_index=True) if all_tuning else pd.DataFrame(),
    )


# =============================================================================
# Random matched / ablations / recording level
# =============================================================================

def build_random_pool(consensus_all, final_features):
    return consensus_all[(consensus_all["pass_count"] >= 1) & (~consensus_all["feature"].isin(set(final_features)))].copy()

def sample_matched_features(pool, final_atlas, rng):
    selected, used = [], set()
    for _, row in final_atlas.iterrows():
        conds = [
            ((pool["family"] == row["family"]) & (pool["band"] == row["band"]) & (pool["indicator"] == row["indicator"]) & (pool["deseas_token"] == row["deseas_token"]) & (pool["is_temporal"] == row["is_temporal"])),
            ((pool["family"] == row["family"]) & (pool["band"] == row["band"]) & (pool["indicator"] == row["indicator"])),
            ((pool["family"] == row["family"]) & (pool["indicator"] == row["indicator"])),
            (pool["family"] == row["family"]),
            pd.Series(True, index=pool.index),
        ]
        chosen = None
        for cond in conds:
            cand = pool[cond & (~pool["feature"].isin(used))]
            if len(cand) > 0:
                chosen = cand.sample(1, random_state=int(rng.integers(0, 1_000_000))).iloc[0]["feature"]
                break
        if chosen is not None:
            selected.append(chosen)
            used.add(chosen)
    return selected

def make_ablation_sets(atlas):
    out = {"consensus_all": atlas["feature"].tolist()}
    temporal = atlas[atlas["is_temporal"]]["feature"].tolist()
    static = atlas[~atlas["is_temporal"]]["feature"].tolist()
    if len(temporal) >= 2: out["temporal_only"] = temporal
    if len(static) >= 2: out["static_only"] = static
    if len(static) >= 2: out["without_temporal"] = static
    raw_only = atlas[atlas["deseas_token"] != "deseas"]["feature"].tolist()
    deseas_only = atlas[atlas["deseas_token"] == "deseas"]["feature"].tolist()
    if len(raw_only) >= 2: out["without_deseasonalized"] = raw_only
    if len(deseas_only) >= 2: out["deseasonalized_only"] = deseas_only
    for fam in sorted(atlas["family"].dropna().unique()):
        subset = atlas[atlas["family"] != fam]["feature"].tolist()
        if len(subset) >= 2:
            out[f"without_family_{str(fam).replace(' ', '_').replace('/', '_')}"] = subset
    return out

def recording_level_from_predictions(pred_df):
    if "recording_id" not in pred_df.columns:
        print("No recording_id column found. Recording-level aggregation skipped.")
        return pd.DataFrame(), pd.DataFrame()
    rec_preds = []
    group_cols = ["feature_set", "test_hive", "model", "threshold_mode", "recording_id"]
    for keys, sub in pred_df.groupby(group_cols):
        feature_set, test_hive, model, th_mode, rec_id = keys
        y_true_rec = int(np.round(np.mean(sub["y_true"].astype(int).values)))
        prob_rec = float(sub["prob_present"].mean())
        threshold = float(sub["threshold"].iloc[0])
        y_pred_rec = int(prob_rec >= threshold)
        rec_preds.append({
            "feature_set": feature_set, "test_hive": test_hive, "model": model,
            "threshold_mode": th_mode, "recording_id": rec_id, "y_true": y_true_rec,
            "prob_present": prob_rec, "prob_absent": 1 - prob_rec,
            "threshold": threshold, "y_pred": y_pred_rec, "n_segments": len(sub),
        })
    rec_df = pd.DataFrame(rec_preds)
    rows = []
    for keys, sub in rec_df.groupby(["feature_set", "test_hive", "model", "threshold_mode"]):
        feature_set, test_hive, model, th_mode = keys
        m = compute_metrics(sub["y_true"], sub["y_pred"], sub["prob_present"])
        rows.append({"feature_set": feature_set, "test_hive": test_hive, "model": model, "threshold_mode": th_mode, "n_recordings": len(sub), **m})
    return pd.DataFrame(rows), rec_df

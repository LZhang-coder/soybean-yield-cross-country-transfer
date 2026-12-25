# -*- coding: utf-8 -*-
"""
09_build_transfer_splits.py
YieldSAT soybean | Cross-country transfer split

原则：
1. Argentina = source domain
2. Brazil = external target，不参与 source 划分、调参和模型选择
3. Argentina 按 farm_group_id 划分 development / holdout
4. 同一 farm 的所有 fields/pixels 必须在同一集合
5. Argentina development 内建立 5-fold GroupKFold
6. 只生成 split/index 文件，不做标准化、不训练模型
"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, GroupKFold

ROOT = Path(os.environ.get("SOYBEAN_PROJECT_ROOT", Path(__file__).resolve().parent)).resolve()
INDEX_PATH = ROOT / "03_processed" / "00_index" / "sample_index.parquet"
OUT = ROOT / "04_splits"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE_COUNTRY = "Argentina"
TARGET_COUNTRY = "Brazil"
HOLDOUT_FARM_FRACTION = 0.20
N_CANDIDATES = 500
N_CV_FOLDS = 5
RANDOM_SEED = 42

def year_distribution(df):
    return df["year"].astype(str).value_counts(normalize=True)

def split_score(full, dev, hold):
    sample_frac = len(hold) / len(full)
    field_frac = hold["field_id"].nunique() / full["field_id"].nunique()
    full_y = year_distribution(full)
    dev_y = year_distribution(dev)
    hold_y = year_distribution(hold)
    years = sorted(full_y.index)
    year_diff = np.mean([
        abs(dev_y.get(y, 0) - full_y.get(y, 0)) + abs(hold_y.get(y, 0) - full_y.get(y, 0))
        for y in years
    ])
    missing_dev = sum(y not in dev_y.index for y in years)
    score = 3 * abs(sample_frac - 0.20) + 2 * abs(field_frac - 0.20) + year_diff + 2 * missing_dev
    return score, sample_frac, field_frac, year_diff, missing_dev

def summarize(name, df):
    return {
        "name": name,
        "n_samples": int(len(df)),
        "n_fields": int(df["field_id"].nunique()),
        "n_farms": int(df["farm_group_id"].nunique()),
        "years": {str(k): int(v) for k, v in df["year"].astype(str).value_counts().sort_index().items()}
    }

def save_group_table(df, name):
    cols = ["country", "farm_group_id", "farm_id", "field_id", "year"]
    keep = [c for c in cols if c in df.columns]
    sort_cols = [c for c in ["farm_group_id", "field_id"] if c in keep]
    df[keep].drop_duplicates().sort_values(sort_cols).to_csv(
        OUT / f"{name}.csv", index=False, encoding="utf-8-sig"
    )

def main():
    idx = pd.read_parquet(INDEX_PATH).reset_index(drop=True)
    required = {"sample_id", "country", "farm_group_id", "field_id", "year"}
    missing = required - set(idx.columns)
    if missing:
        raise ValueError(f"sample_index missing columns: {sorted(missing)}")
    if idx["sample_id"].duplicated().any():
        raise ValueError("sample_id is not unique")

    arg = idx[idx["country"] == SOURCE_COUNTRY].copy()
    bra = idx[idx["country"] == TARGET_COUNTRY].copy()
    if len(arg) == 0 or len(bra) == 0:
        raise ValueError("Argentina or Brazil samples are missing")

    best = None
    groups = arg["farm_group_id"].to_numpy()
    for seed in range(RANDOM_SEED, RANDOM_SEED + N_CANDIDATES):
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=HOLDOUT_FARM_FRACTION,
            random_state=seed
        )
        dev_pos, hold_pos = next(splitter.split(arg, groups=groups))
        dev = arg.iloc[dev_pos]
        hold = arg.iloc[hold_pos]
        score, sample_frac, field_frac, year_diff, missing_dev = split_score(arg, dev, hold)
        rec = (score, seed, dev_pos, hold_pos, sample_frac, field_frac, year_diff, missing_dev)
        if best is None or rec[0] < best[0]:
            best = rec

    score, best_seed, dev_pos, hold_pos, sample_frac, field_frac, year_diff, missing_dev = best
    arg_dev = arg.iloc[dev_pos].copy()
    arg_hold = arg.iloc[hold_pos].copy()

    if set(arg_dev["farm_group_id"]) & set(arg_hold["farm_group_id"]):
        raise RuntimeError("Farm leakage between development and holdout")
    if set(arg_dev["sample_id"]) & set(arg_hold["sample_id"]):
        raise RuntimeError("Sample leakage detected")

    arg_dev = arg_dev.reset_index().rename(columns={"index": "master_row"})
    gkf = GroupKFold(n_splits=N_CV_FOLDS)
    arg_dev["cv_fold"] = -1
    for fold, (_, val_pos) in enumerate(
        gkf.split(arg_dev, groups=arg_dev["farm_group_id"]), start=1
    ):
        arg_dev.loc[val_pos, "cv_fold"] = fold
    if (arg_dev["cv_fold"] < 1).any():
        raise RuntimeError("CV fold assignment failed")

    dev_indices = np.sort(arg_dev["master_row"].to_numpy(dtype=np.int64))
    hold_indices = np.sort(arg_hold.index.to_numpy(dtype=np.int64))
    brazil_indices = np.sort(bra.index.to_numpy(dtype=np.int64))

    np.save(OUT / "argentina_development_indices.npy", dev_indices)
    np.save(OUT / "argentina_holdout_indices.npy", hold_indices)
    np.save(OUT / "brazil_external_indices.npy", brazil_indices)

    assignment = pd.DataFrame({
        "sample_id": idx["sample_id"].to_numpy(),
        "country": idx["country"].to_numpy(),
        "field_id": idx["field_id"].to_numpy(),
        "farm_group_id": idx["farm_group_id"].to_numpy(),
        "year": idx["year"].to_numpy(),
        "split_role": "UNASSIGNED",
        "cv_fold": 0
    })
    assignment.loc[dev_indices, "split_role"] = "Argentina_development"
    assignment.loc[hold_indices, "split_role"] = "Argentina_holdout"
    assignment.loc[brazil_indices, "split_role"] = "Brazil_external"

    fold_map = arg_dev.set_index("master_row")["cv_fold"]
    assignment.loc[dev_indices, "cv_fold"] = fold_map.loc[dev_indices].to_numpy(dtype=int)

    if (assignment["split_role"] == "UNASSIGNED").any():
        raise RuntimeError("Unassigned samples detected")

    assignment.to_parquet(OUT / "sample_split_assignment.parquet", index=False)
    save_group_table(arg_dev, "Argentina_development_fields")
    save_group_table(arg_hold, "Argentina_holdout_fields")
    save_group_table(bra, "Brazil_external_fields")

    arg_dev[[
        "master_row", "sample_id", "farm_group_id", "field_id", "year", "cv_fold"
    ]].to_parquet(OUT / "Argentina_development_cv_folds.parquet", index=False)

    summary = {
        "status": "PASS",
        "source_country": SOURCE_COUNTRY,
        "target_country": TARGET_COUNTRY,
        "group_key": "farm_group_id",
        "selected_seed": int(best_seed),
        "holdout_target_farm_fraction": HOLDOUT_FARM_FRACTION,
        "actual_holdout_sample_fraction": float(sample_frac),
        "actual_holdout_field_fraction": float(field_frac),
        "year_distribution_difference": float(year_diff),
        "missing_years_in_development": int(missing_dev),
        "Argentina_all": summarize("Argentina_all", arg),
        "Argentina_development": summarize("Argentina_development", arg_dev),
        "Argentina_holdout": summarize("Argentina_holdout", arg_hold),
        "Brazil_external": summarize("Brazil_external", bra),
        "cv_folds": N_CV_FOLDS
    }

    with open(OUT / "TRANSFER_SPLIT_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("TRANSFER SPLIT: PASS")
    print(f"Best seed               : {best_seed}")
    print(f"Argentina development   : {len(arg_dev):,} samples | {arg_dev['field_id'].nunique()} fields | {arg_dev['farm_group_id'].nunique()} farms")
    print(f"Argentina holdout       : {len(arg_hold):,} samples | {arg_hold['field_id'].nunique()} fields | {arg_hold['farm_group_id'].nunique()} farms")
    print(f"Brazil external         : {len(bra):,} samples | {bra['field_id'].nunique()} fields | {bra['farm_group_id'].nunique()} farms")
    print(f"Holdout sample fraction : {sample_frac:.3f}")
    print(f"Holdout field fraction  : {field_frac:.3f}")
    print(f"CV folds                : {N_CV_FOLDS}")
    print("=" * 80)

if __name__ == "__main__":
    main()


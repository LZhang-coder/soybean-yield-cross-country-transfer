# -*- coding: utf-8 -*-
"""
33_evaluate_farm_bayes_ARG_BRA.py

最终独立验证：
- 模型来自farm-disjoint Bayesian optimization + farm early stopping
- Argentina unseen-farm holdout
- Brazil external
- pixel + field
- R2 / RMSE / MAE / NRMSE
- 两个独立测试集不参与任何训练/调参/early stopping
"""
from pathlib import Path
import gc,json,joblib
import numpy as np
import pandas as pd
import torch
from utils.config_loader import CFG
from utils.metrics import regression_metrics
from models.factory import build_dl_model

ROOT=CFG.PROJECT_ROOT
INPUT_DIR=ROOT/"03_processed"/"05_model_inputs"
INDEX_PATH=CFG.INDEX_PATH
Y_PATH=ROOT/"03_processed"/"00_index"/"y.npy"
XT_PATH=INPUT_DIR/"X_temporal.npy"
XS_PATH=INPUT_DIR/"X_static.npy"
XB_PATH=INPUT_DIR/"X_tabular.npy"

OUT_ROOT=ROOT/"05_model_results"/"MAIN_FARM_BAYES_ARG_DEV"
SPLIT_DIR=OUT_ROOT/"00_split_scaler"
SEARCH_ROOT=OUT_ROOT/"01_bayes_search"
MODEL_ROOT=OUT_ROOT/"02_models"
EVAL_ROOT=OUT_ROOT/"04_independent_evaluation"
EVAL_ROOT.mkdir(parents=True,exist_ok=True)

# ============================================================
# 指定最终独立验证模型
# ============================================================
MODELS_TO_TEST=[
    "M02_XGB",
    "M03_CNN",
    "M04_LSTM",
    "M05_Transformer",
    "M06_CNNTransformerEF",
    "M07_CNNLSTMEF",
    "M08_CNNTransformerLF",
    "M09_CNNLSTMLF",
    "M10_LSTMTransformerLF",
]

PRED_BATCH_SIZE=getattr(CFG,"PRED_BATCH_SIZE",32768)
DL_MODELS=set(CFG.MODEL_ORDER[2:])

DOMAINS={
    "Argentina_holdout":CFG.HOLDOUT_INDICES_PATH,
    "Brazil_external":CFG.BRAZIL_INDICES_PATH
}

# ============================================================
# 基础
# ============================================================
def load_best_params(model_id):
    path=SEARCH_ROOT/model_id/"best_params.json"

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path,"r",encoding="utf-8") as f:
        return json.load(f)["params"]

def load_scaler():
    z=np.load(
        SPLIT_DIR/"train80_farm_scaler.npz"
    )

    return {
        k:z[k].astype("float32")
        for k in z.files
    }

def scale_batch(ids,XT,XS,scaler):
    xt=np.asarray(
        XT[ids],
        dtype=np.float32
    )

    xs=np.asarray(
        XS[ids],
        dtype=np.float32
    )

    xt=(
        xt
        - scaler["temporal_mean"][None,None,:]
    )/scaler["temporal_scale"][None,None,:]

    xs=(
        xs
        - scaler["static_mean"][None,:]
    )/scaler["static_scale"][None,:]

    if (
        not np.isfinite(xt).all()
        or not np.isfinite(xs).all()
    ):
        raise FloatingPointError(
            "Scaled independent-test input contains NaN/Inf"
        )

    return xt,xs

def get_device():
    return torch.device(
        "cuda"
        if getattr(CFG,"DEVICE","cuda")=="cuda"
        and torch.cuda.is_available()
        else "cpu"
    )

# ============================================================
# Prediction
# ============================================================
@torch.no_grad()
def predict_dl(model,ids,XT,XS,Y,scaler,device):
    model.eval()
    yt=[]
    yp=[]

    for s in range(
        0,
        len(ids),
        PRED_BATCH_SIZE
    ):
        q=ids[s:s+PRED_BATCH_SIZE]

        xt,xs=scale_batch(
            q,XT,XS,scaler
        )

        xt=torch.from_numpy(
            xt
        ).to(
            device,
            non_blocking=True
        )

        xs=torch.from_numpy(
            xs
        ).to(
            device,
            non_blocking=True
        )

        pred=model(xt,xs)  # FP32 independent prediction

        if not torch.isfinite(pred).all():
            raise FloatingPointError(
                "Independent DL prediction contains NaN/Inf"
            )

        yt.append(
            np.asarray(
                Y[q],
                dtype=np.float32
            )
        )

        yp.append(
            pred.float()
            .cpu()
            .numpy()
            .astype("float32")
        )

    return (
        np.concatenate(yt),
        np.concatenate(yp)
    )

def predict_ml(model,ids,XB,Y,batch_size=50000):
    yt=[]
    yp=[]

    for s in range(
        0,
        len(ids),
        batch_size
    ):
        q=ids[s:s+batch_size]

        x=np.asarray(
            XB[q],
            dtype=np.float32
        )

        yt.append(
            np.asarray(
                Y[q],
                dtype=np.float32
            )
        )

        yp.append(
            np.asarray(
                model.predict(x),
                dtype=np.float32
            )
        )

    return (
        np.concatenate(yt),
        np.concatenate(yp)
    )

# ============================================================
# Pixel / field表
# ============================================================
def meta_columns(idx):
    preferred=[
        "sample_id",
        "country",
        "provider",
        "data_provider",
        "farm_id",
        "farm_group_id",
        "field_id",
        "year",
        "row",
        "col",
        "x",
        "y",
        "lon",
        "lat",
        "seeding_date",
        "harvesting_date"
    ]

    return [
        c for c in preferred
        if c in idx.columns
    ]

def build_pixel(idx,ids,y,p):
    ids=np.asarray(
        ids,
        dtype=np.int64
    )

    df=idx.iloc[
        ids
    ][meta_columns(idx)].copy().reset_index(
        drop=True
    )

    df.insert(
        0,
        "master_row",
        ids
    )

    df["y_true"]=np.asarray(
        y,
        dtype=np.float32
    )

    df["y_pred"]=np.asarray(
        p,
        dtype=np.float32
    )

    df["residual"]=(
        df["y_pred"]
        - df["y_true"]
    ).astype("float32")

    df["abs_error"]=np.abs(
        df["residual"]
    ).astype("float32")

    df["squared_error"]=(
        df["residual"]**2
    ).astype("float32")

    return df

def aggregate_field(pixel):
    group_cols=[
        c for c in [
            "country",
            "provider",
            "data_provider",
            "farm_id",
            "farm_group_id",
            "field_id",
            "year"
        ]
        if c in pixel.columns
    ]

    g=pixel.groupby(
        group_cols,
        sort=False,
        dropna=False
    )

    field=g.agg(
        n_pixels=(
            "y_true",
            "size"
        ),
        yield_observed_mean=(
            "y_true",
            "mean"
        ),
        yield_predicted_mean=(
            "y_pred",
            "mean"
        ),
        yield_observed_std=(
            "y_true",
            "std"
        ),
        yield_predicted_std=(
            "y_pred",
            "std"
        ),
        within_field_RMSE=(
            "squared_error",
            lambda x:float(
                np.sqrt(
                    np.mean(x)
                )
            )
        ),
        within_field_MAE=(
            "abs_error",
            "mean"
        ),
        within_field_bias=(
            "residual",
            "mean"
        )
    ).reset_index()

    field["residual_mean"]=(
        field["yield_predicted_mean"]
        - field["yield_observed_mean"]
    )

    field["absolute_error_mean"]=np.abs(
        field["residual_mean"]
    )

    for c in [
        "lon",
        "lat",
        "x",
        "y"
    ]:
        if c in pixel.columns:
            coord=g[c].mean().reset_index(
                name=f"{c}_centroid"
            )

            field=field.merge(
                coord,
                on=group_cols,
                how="left",
                validate="one_to_one"
            )

    return field

# ============================================================
# Metrics
# ============================================================
def metric_row(model_id,domain,scale,y,p):
    m=regression_metrics(
        np.asarray(y),
        np.asarray(p)
    )

    return {
        "model_id":model_id,
        "model_name":CFG.MODEL_DISPLAY_NAMES[model_id],
        "domain":domain,
        "scale":scale,
        "N":int(len(y)),
        **{
            k:float(v)
            for k,v in m.items()
        }
    }

# ============================================================
# Main
# ============================================================
def main():
    idx=pd.read_parquet(
        INDEX_PATH
    ).reset_index(drop=True)

    Y=np.load(
        Y_PATH,
        mmap_mode="r"
    )

    XT=np.load(
        XT_PATH,
        mmap_mode="r"
    )

    XS=np.load(
        XS_PATH,
        mmap_mode="r"
    )

    XB=np.load(
        XB_PATH,
        mmap_mode="r"
    )

    scaler=load_scaler()
    device=get_device()

    domains={
        name:np.load(path).astype(np.int64)
        for name,path in DOMAINS.items()
    }

    train_ids=np.load(
        SPLIT_DIR/"train80_farm_indices.npy"
    ).astype(np.int64)

    val_ids=np.load(
        SPLIT_DIR/"val20_farm_indices.npy"
    ).astype(np.int64)

    # --------------------------------------------------------
    # 最终泄漏检查
    # --------------------------------------------------------
    train_farms=set(
        idx.iloc[train_ids][
            "farm_group_id"
        ].astype(str)
    )

    val_farms=set(
        idx.iloc[val_ids][
            "farm_group_id"
        ].astype(str)
    )

    if train_farms & val_farms:
        raise RuntimeError(
            "Farm leakage between train and validation"
        )

    arg_hold_ids=domains[
        "Argentina_holdout"
    ]

    arg_hold_farms=set(
        idx.iloc[arg_hold_ids][
            "farm_group_id"
        ].astype(str)
    )

    if (
        train_farms & arg_hold_farms
        or val_farms & arg_hold_farms
    ):
        raise RuntimeError(
            "Argentina holdout farm leakage detected"
        )

    for domain,ids in domains.items():
        if (
            np.intersect1d(train_ids,ids).size
            or np.intersect1d(val_ids,ids).size
        ):
            raise RuntimeError(
                f"Pixel leakage detected: {domain}"
            )

    print("="*90)
    print("FINAL LEAKAGE CHECK: PASS")
    print(f"Train farms       : {len(train_farms)}")
    print(f"Validation farms  : {len(val_farms)}")
    print(f"ARG holdout farms : {len(arg_hold_farms)}")
    print("="*90)

    all_rows=[]
    gap_rows=[]

    # ========================================================
    # Models
    # ========================================================
    for model_id in MODELS_TO_TEST:
        params=load_best_params(
            model_id
        )

        run=MODEL_ROOT/model_id

        model_path=run/(
            "model.pt"
            if model_id in DL_MODELS
            else "model.joblib"
        )

        if not model_path.exists():
            print(
                f"[SKIP] {model_id}: "
                f"{model_path} not found"
            )
            continue

        print("\n"+"="*100)
        print(
            f"INDEPENDENT TEST | "
            f"{model_id} | "
            f"{CFG.MODEL_DISPLAY_NAMES[model_id]}"
        )
        print("="*100)

        if model_id in DL_MODELS:
            model=build_dl_model(
                model_id,
                params
            )

            state=torch.load(
                model_path,
                map_location=device,
                weights_only=True
            )

            model.load_state_dict(
                state
            )

            model=model.to(
                device
            )

            model.eval()

        else:
            model=joblib.load(
                model_path
            )

        out=EVAL_ROOT/model_id
        pred_dir=out/"predictions"
        metric_dir=out/"metrics"

        pred_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        metric_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        model_rows=[]

        # ----------------------------------------------------
        # 两个独立domain
        # ----------------------------------------------------
        for domain,ids in domains.items():
            if model_id in DL_MODELS:
                y,p=predict_dl(
                    model,
                    ids,
                    XT,XS,Y,
                    scaler,
                    device
                )
            else:
                y,p=predict_ml(
                    model,
                    ids,
                    XB,Y
                )

            pixel=build_pixel(
                idx,
                ids,
                y,p
            )

            field=aggregate_field(
                pixel
            )

            pm=metric_row(
                model_id,
                domain,
                "pixel",
                y,p
            )

            fm=metric_row(
                model_id,
                domain,
                "field",
                field[
                    "yield_observed_mean"
                ].to_numpy(),
                field[
                    "yield_predicted_mean"
                ].to_numpy()
            )

            fm["N_fields"]=int(
                len(field)
            )

            pixel.to_parquet(
                pred_dir/
                f"{domain}_pixel_predictions.parquet",
                index=False
            )

            field.to_csv(
                pred_dir/
                f"{domain}_field_predictions.csv",
                index=False,
                encoding="utf-8-sig"
            )

            pd.DataFrame(
                [pm]
            ).to_csv(
                metric_dir/
                f"{domain}_pixel_metrics.csv",
                index=False
            )

            pd.DataFrame(
                [fm]
            ).to_csv(
                metric_dir/
                f"{domain}_field_metrics.csv",
                index=False
            )

            pd.DataFrame(
                [pm,fm]
            ).to_csv(
                metric_dir/
                f"{domain}_metrics_all_scales.csv",
                index=False
            )

            model_rows.extend(
                [pm,fm]
            )

            all_rows.extend(
                [pm,fm]
            )

            print(
                f"{domain:20s} PIXEL "
                f"R2={pm['R2']:.4f} "
                f"RMSE={pm['RMSE']:.4f} "
                f"MAE={pm['MAE']:.4f} "
                f"NRMSE={pm['NRMSE']:.2f}%"
            )

            print(
                f"{domain:20s} FIELD "
                f"R2={fm['R2']:.4f} "
                f"RMSE={fm['RMSE']:.4f} "
                f"MAE={fm['MAE']:.4f} "
                f"NRMSE={fm['NRMSE']:.2f}% "
                f"| N={len(field)}"
            )

            del pixel,field,y,p
            gc.collect()

        # ----------------------------------------------------
        # Transfer gap
        # ----------------------------------------------------
        md=pd.DataFrame(
            model_rows
        )

        md.to_csv(
            out/"all_independent_metrics.csv",
            index=False,
            encoding="utf-8-sig"
        )

        for scale in [
            "pixel",
            "field"
        ]:
            a=md[
                (md["domain"]=="Argentina_holdout")
                & (md["scale"]==scale)
            ].iloc[0]

            b=md[
                (md["domain"]=="Brazil_external")
                & (md["scale"]==scale)
            ].iloc[0]

            gap={
                "model_id":model_id,
                "model_name":CFG.MODEL_DISPLAY_NAMES[model_id],
                "scale":scale,

                "ARG_R2":a["R2"],
                "BRA_R2":b["R2"],
                "Delta_R2_ARG_minus_BRA":
                    a["R2"]-b["R2"],

                "ARG_RMSE":a["RMSE"],
                "BRA_RMSE":b["RMSE"],
                "Delta_RMSE_BRA_minus_ARG":
                    b["RMSE"]-a["RMSE"],

                "ARG_MAE":a["MAE"],
                "BRA_MAE":b["MAE"],
                "Delta_MAE_BRA_minus_ARG":
                    b["MAE"]-a["MAE"],

                "ARG_NRMSE":a["NRMSE"],
                "BRA_NRMSE":b["NRMSE"]
            }

            gap_rows.append(
                gap
            )

        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ========================================================
    # Overall outputs
    # ========================================================
    summary=pd.DataFrame(
        all_rows
    )

    gaps=pd.DataFrame(
        gap_rows
    )

    summary.to_csv(
        EVAL_ROOT/
        "all_models_independent_pixel_field_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_excel(
        EVAL_ROOT/
        "all_models_independent_pixel_field_metrics.xlsx",
        index=False
    )

    gaps.to_csv(
        EVAL_ROOT/
        "all_models_transfer_gap.csv",
        index=False,
        encoding="utf-8-sig"
    )

    gaps.to_excel(
        EVAL_ROOT/
        "all_models_transfer_gap.xlsx",
        index=False
    )

    print("\n"+"="*115)
    print("FARM-BAYES FINAL INDEPENDENT EVALUATION")
    print("="*115)

    for domain in [
        "Argentina_holdout",
        "Brazil_external"
    ]:
        for scale in [
            "pixel",
            "field"
        ]:
            sub=summary[
                (summary["domain"]==domain)
                & (summary["scale"]==scale)
            ].sort_values(
                "R2",
                ascending=False
            )

            print(
                f"\n{domain} | {scale}"
            )

            cols=[
                "model_id",
                "model_name",
                "R2",
                "RMSE",
                "MAE",
                "NRMSE"
            ]

            if (
                scale=="field"
                and "N_fields" in sub.columns
            ):
                cols.append(
                    "N_fields"
                )

            print(
                sub[cols].to_string(
                    index=False
                )
            )

    print(
        f"\nOutput: {EVAL_ROOT}"
    )

if __name__=="__main__":
    main()


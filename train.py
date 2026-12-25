# -*- coding: utf-8 -*-
"""
32_train_farm_bayes_best_models.py

使用31得到的Bayesian最佳参数重新训练：
- Argentina development train80 farms -> training
- Argentina development val20 farms   -> early stopping
- 保存best checkpoint
- Argentina holdout / Brazil仍完全不使用
"""
from pathlib import Path
from contextlib import nullcontext
import gc,json,time,joblib
import numpy as np
import pandas as pd
import torch
from utils.config_loader import CFG
from utils.io_utils import set_global_seed
from utils.metrics import regression_metrics
from models.factory import build_dl_model
from models.rf import build_rf
from models.xgboost_model import build_xgb

ROOT=CFG.PROJECT_ROOT
INPUT_DIR=ROOT/"03_processed"/"05_model_inputs"
Y_PATH=ROOT/"03_processed"/"00_index"/"y.npy"
XT_PATH=INPUT_DIR/"X_temporal.npy"
XS_PATH=INPUT_DIR/"X_static.npy"
XB_PATH=INPUT_DIR/"X_tabular.npy"

OUT_ROOT=ROOT/"05_model_results"/"MAIN_FARM_BAYES_ARG_DEV"
SPLIT_DIR=OUT_ROOT/"00_split_scaler"
SEARCH_ROOT=OUT_ROOT/"01_bayes_search"
MODEL_ROOT=OUT_ROOT/"02_models"
SUMMARY_ROOT=OUT_ROOT/"03_internal_validation"
MODEL_ROOT.mkdir(parents=True,exist_ok=True)
SUMMARY_ROOT.mkdir(parents=True,exist_ok=True)

# ============================================================
# 指定需要正式训练的模型
# ============================================================
MODELS_TO_TRAIN=[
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

SEED=getattr(CFG,"SEED",212)
FORCE_RETRAIN=False
DL_MAX_EPOCHS=250
DL_PATIENCE=10
MIN_DELTA=1e-8
XGB_PATIENCE=120
BATCH_SIZE=getattr(CFG,"BATCH_SIZE",2048)
PRED_BATCH_SIZE=getattr(CFG,"PRED_BATCH_SIZE",32768)
GRAD_CLIP=getattr(CFG,"GRAD_CLIP_NORM",5.0)
DL_MODELS=set(CFG.MODEL_ORDER[2:])

# ============================================================
# 工具函数
# ============================================================
def load_best_params(model_id):
    path=SEARCH_ROOT/model_id/"best_params.json"
    if not path.exists():
        raise FileNotFoundError(f"Bayesian result not found: {path}")
    with open(path,"r",encoding="utf-8") as f:
        return json.load(f)["params"]

def load_scaler():
    z=np.load(SPLIT_DIR/"train80_farm_scaler.npz")
    return {k:z[k].astype("float32") for k in z.files}

def scale_batch(ids,XT,XS,scaler):
    xt=np.asarray(XT[ids],dtype=np.float32)
    xs=np.asarray(XS[ids],dtype=np.float32)
    xt=(xt-scaler["temporal_mean"][None,None,:])/scaler["temporal_scale"][None,None,:]
    xs=(xs-scaler["static_mean"][None,:])/scaler["static_scale"][None,:]
    if not np.isfinite(xt).all() or not np.isfinite(xs).all():
        raise FloatingPointError("Scaled input contains NaN/Inf")
    return xt,xs

def get_device():
    return torch.device("cuda" if getattr(CFG,"DEVICE","cuda")=="cuda" and torch.cuda.is_available() else "cpu")

def get_amp_dtype(device):
    if device.type!="cuda" or not getattr(CFG,"USE_AMP",True):
        return None
    if hasattr(torch.cuda,"is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16

def get_grad_scaler(device,dtype):
    enabled=device.type=="cuda" and dtype==torch.float16
    try:
        return torch.amp.GradScaler("cuda",enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)

def metric_prefix(prefix,y,p):
    m=regression_metrics(np.asarray(y),np.asarray(p))
    return {f"{prefix}_{k}":float(v) for k,v in m.items()}

# ============================================================
# DL validation/prediction
# ============================================================
@torch.no_grad()
def eval_dl_mse(model,ids,XT,XS,Y,scaler,device):
    model.eval()
    sse=0.0
    n=0

    for s in range(0,len(ids),PRED_BATCH_SIZE):
        q=ids[s:s+PRED_BATCH_SIZE]
        xt,xs=scale_batch(q,XT,XS,scaler)
        y=np.asarray(Y[q],dtype=np.float32)

        xt=torch.from_numpy(xt).to(device,non_blocking=True)
        xs=torch.from_numpy(xs).to(device,non_blocking=True)
        yt=torch.from_numpy(y).to(device,non_blocking=True)

        pred=model(xt,xs)
        err=(pred.float()-yt.float())**2

        if not torch.isfinite(err).all():
            raise FloatingPointError("Validation contains NaN/Inf")

        sse+=float(err.sum().cpu())
        n+=len(q)

    return sse/max(n,1)

@torch.no_grad()
def predict_dl(model,ids,XT,XS,Y,scaler,device):
    model.eval()
    yt=[]
    yp=[]

    for s in range(0,len(ids),PRED_BATCH_SIZE):
        q=ids[s:s+PRED_BATCH_SIZE]
        xt,xs=scale_batch(q,XT,XS,scaler)

        xt=torch.from_numpy(xt).to(device,non_blocking=True)
        xs=torch.from_numpy(xs).to(device,non_blocking=True)

        pred=model(xt,xs)

        if not torch.isfinite(pred).all():
            raise FloatingPointError("Prediction contains NaN/Inf")

        yt.append(np.asarray(Y[q],dtype=np.float32))
        yp.append(pred.float().cpu().numpy().astype("float32"))

    return np.concatenate(yt),np.concatenate(yp)

def predict_ml(model,ids,XB,Y,batch_size=50000):
    yt=[]
    yp=[]

    for s in range(0,len(ids),batch_size):
        q=ids[s:s+batch_size]
        x=np.asarray(XB[q],dtype=np.float32)

        yt.append(np.asarray(Y[q],dtype=np.float32))
        yp.append(np.asarray(model.predict(x),dtype=np.float32))

    return np.concatenate(yt),np.concatenate(yp)

# ============================================================
# DL正式训练
# ============================================================
def train_dl(model,params,train_ids,val_ids,XT,XS,Y,scaler,out):
    set_global_seed(SEED)

    device=get_device()
    dtype=get_amp_dtype(device)
    gs=get_grad_scaler(device,dtype)
    model=model.to(device)

    lr=params.get("lr",params.get("learning_rate"))
    if lr is None:
        raise KeyError("DL params require lr or learning_rate")

    opt=torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(params.get("weight_decay",0.0))
    )

    rng=np.random.default_rng(SEED)
    best=np.inf
    best_epoch=0
    bad=0
    hist=[]
    ckpt=out/"model.pt"

    if ckpt.exists():
        ckpt.unlink()

    print(
        f"DL precision: train_amp="
        f"{dtype if dtype is not None else 'FP32'}, validation=FP32"
    )

    for epoch in range(1,DL_MAX_EPOCHS+1):
        t0=time.time()
        model.train()

        order=np.arange(len(train_ids),dtype=np.int64)
        rng.shuffle(order)

        loss_sum=0.0
        n_seen=0

        for s in range(0,len(order),BATCH_SIZE):
            q=train_ids[order[s:s+BATCH_SIZE]]
            xt,xs=scale_batch(q,XT,XS,scaler)
            y=np.asarray(Y[q],dtype=np.float32)

            xt=torch.from_numpy(xt).to(device,non_blocking=True)
            xs=torch.from_numpy(xs).to(device,non_blocking=True)
            yt=torch.from_numpy(y).to(device,non_blocking=True)

            opt.zero_grad(set_to_none=True)

            ctx=torch.amp.autocast(
                device_type="cuda",
                dtype=dtype
            ) if device.type=="cuda" and dtype is not None else nullcontext()

            with ctx:
                pred=model(xt,xs)
                loss=((pred-yt)**2).mean()

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Training loss NaN/Inf at epoch {epoch}")

            gs.scale(loss).backward()
            gs.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP
            )
            gs.step(opt)
            gs.update()

            loss_sum+=float(loss.detach().cpu())*len(q)
            n_seen+=len(q)

        train_mse=loss_sum/max(n_seen,1)
        val_mse=eval_dl_mse(
            model,val_ids,XT,XS,Y,scaler,device
        )

        hist.append({
            "epoch":epoch,
            "train_MSE":train_mse,
            "val_MSE":val_mse,
            "seconds":time.time()-t0
        })

        print(
            f"epoch={epoch:03d} "
            f"trainMSE={train_mse:.6f} "
            f"valMSE={val_mse:.6f}"
        )

        if val_mse<best-MIN_DELTA:
            best=val_mse
            best_epoch=epoch
            bad=0
            torch.save(model.state_dict(),ckpt)
        else:
            bad+=1

            if bad>=DL_PATIENCE:
                print(
                    f"Early stopping | "
                    f"best_epoch={best_epoch} | "
                    f"best_val_MSE={best:.6f}"
                )
                break

    pd.DataFrame(hist).to_csv(
        out/"training_history.csv",
        index=False
    )

    if best_epoch<=0 or not ckpt.exists():
        raise RuntimeError("No valid DL checkpoint produced")

    model.load_state_dict(
        torch.load(
            ckpt,
            map_location=device,
            weights_only=True
        )
    )

    return model,best_epoch,len(hist),best,device

# ============================================================
# XGBoost
# ============================================================
def train_xgb(params,train_ids,val_ids,XB,Y,out):
    xtr=np.asarray(XB[train_ids],dtype=np.float32)
    ytr=np.asarray(Y[train_ids],dtype=np.float32)
    xva=np.asarray(XB[val_ids],dtype=np.float32)
    yva=np.asarray(Y[val_ids],dtype=np.float32)

    model=build_xgb(
        params,
        early_stopping_rounds=XGB_PATIENCE
    )

    try:
        try:
            model.fit(
                xtr,ytr,
                eval_set=[(xva,yva)],
                verbose=False
            )
        except TypeError:
            model.fit(
                xtr,ytr,
                eval_set=[(xva,yva)]
            )

    except Exception as e:
        if "cuda" not in str(e).lower() and "gpu" not in str(e).lower():
            raise

        print(f"XGBoost GPU failed, fallback CPU: {e}")

        old=CFG.XGB_USE_GPU

        try:
            CFG.XGB_USE_GPU=False

            model=build_xgb(
                params,
                early_stopping_rounds=XGB_PATIENCE
            )

            try:
                model.fit(
                    xtr,ytr,
                    eval_set=[(xva,yva)],
                    verbose=False
                )
            except TypeError:
                model.fit(
                    xtr,ytr,
                    eval_set=[(xva,yva)]
                )

        finally:
            CFG.XGB_USE_GPU=old

    joblib.dump(
        model,
        out/"model.joblib",
        compress=3
    )

    bi=getattr(model,"best_iteration",None)
    best_iteration=None if bi is None else int(bi)

    y_train=np.asarray(Y[train_ids],dtype=np.float32)
    p_train=np.asarray(model.predict(xtr),dtype=np.float32)
    y_val=np.asarray(Y[val_ids],dtype=np.float32)
    p_val=np.asarray(model.predict(xva),dtype=np.float32)

    del xtr,xva,ytr,yva

    return model,best_iteration,y_train,p_train,y_val,p_val

# ============================================================
# Main
# ============================================================
def main():
    train_ids=np.load(
        SPLIT_DIR/"train80_farm_indices.npy"
    ).astype(np.int64)

    val_ids=np.load(
        SPLIT_DIR/"val20_farm_indices.npy"
    ).astype(np.int64)

    scaler=load_scaler()

    Y=np.load(Y_PATH,mmap_mode="r")
    XT=np.load(XT_PATH,mmap_mode="r")
    XS=np.load(XS_PATH,mmap_mode="r")
    XB=np.load(XB_PATH,mmap_mode="r")

    rows=[]

    for model_id in MODELS_TO_TRAIN:
        params=load_best_params(model_id)

        out=MODEL_ROOT/model_id
        out.mkdir(parents=True,exist_ok=True)

        model_path=out/(
            "model.pt"
            if model_id in DL_MODELS
            else "model.joblib"
        )

        metric_path=out/"internal_metrics.csv"

        if (
            model_path.exists()
            and metric_path.exists()
            and not FORCE_RETRAIN
        ):
            print(f"[RESUME] {model_id}")
            rows.append(
                pd.read_csv(metric_path).iloc[0].to_dict()
            )
            continue

        print("\n"+"="*100)
        print(
            f"TRAIN FARM-BAYES BEST | "
            f"{model_id} | "
            f"{CFG.MODEL_DISPLAY_NAMES[model_id]}"
        )
        print("="*100)

        t0=time.time()
        best_epoch=None
        epochs_ran=None
        best_iteration=None
        best_val_mse=None

        if model_id=="M01_RF":
            model=build_rf(params)

            x=np.asarray(
                XB[train_ids],
                dtype=np.float32
            )

            y=np.asarray(
                Y[train_ids],
                dtype=np.float32
            )

            model.fit(x,y)

            joblib.dump(
                model,
                model_path,
                compress=3
            )

            del x,y

            y_train,p_train=predict_ml(
                model,train_ids,XB,Y
            )

            y_val,p_val=predict_ml(
                model,val_ids,XB,Y
            )

        elif model_id=="M02_XGB":
            (
                model,
                best_iteration,
                y_train,
                p_train,
                y_val,
                p_val
            )=train_xgb(
                params,
                train_ids,
                val_ids,
                XB,Y,out
            )

        else:
            model=build_dl_model(
                model_id,
                params
            )

            (
                model,
                best_epoch,
                epochs_ran,
                best_val_mse,
                device
            )=train_dl(
                model,
                params,
                train_ids,
                val_ids,
                XT,XS,Y,
                scaler,
                out
            )

            y_train,p_train=predict_dl(
                model,
                train_ids,
                XT,XS,Y,
                scaler,
                device
            )

            y_val,p_val=predict_dl(
                model,
                val_ids,
                XT,XS,Y,
                scaler,
                device
            )

        row={
            "model_id":model_id,
            "model_name":CFG.MODEL_DISPLAY_NAMES[model_id],
            "n_train":int(len(train_ids)),
            "n_validation":int(len(val_ids)),
            "best_epoch":best_epoch,
            "epochs_ran":epochs_ran,
            "best_iteration":best_iteration,
            "best_val_MSE":best_val_mse,
            "seconds":time.time()-t0
        }

        row.update(
            metric_prefix(
                "train_pixel",
                y_train,
                p_train
            )
        )

        row.update(
            metric_prefix(
                "val_pixel",
                y_val,
                p_val
            )
        )

        pd.DataFrame([row]).to_csv(
            metric_path,
            index=False
        )

        with open(
            out/"run_config.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump({
                "model_id":model_id,
                "model_name":CFG.MODEL_DISPLAY_NAMES[model_id],
                "params":params,
                "hyperparameter_source":"farm-disjoint Bayesian optimization",
                "training":"Argentina development train80 farms",
                "validation":"Argentina development val20 farms",
                "Argentina_holdout_used":False,
                "Brazil_external_used":False
            },f,ensure_ascii=False,indent=2)

        rows.append(row)

        print(
            pd.DataFrame([row])[
                [
                    "model_id",
                    "best_epoch",
                    "best_iteration",
                    "train_pixel_R2",
                    "val_pixel_R2",
                    "val_pixel_RMSE",
                    "val_pixel_MAE",
                    "val_pixel_NRMSE"
                ]
            ].to_string(index=False)
        )

        del model,y_train,p_train,y_val,p_val
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary=pd.DataFrame(rows)

    if len(summary):
        summary=summary.sort_values(
            "val_pixel_R2",
            ascending=False
        )

        summary.to_csv(
            SUMMARY_ROOT/"farm_bayes_internal_pixel_metrics.csv",
            index=False,
            encoding="utf-8-sig"
        )

        summary.to_excel(
            SUMMARY_ROOT/"farm_bayes_internal_pixel_metrics.xlsx",
            index=False
        )

        print("\n"+"="*110)
        print("FARM-DISJOINT INTERNAL VALIDATION SUMMARY")
        print("="*110)

        print(
            summary[
                [
                    "model_id",
                    "model_name",
                    "best_epoch",
                    "best_iteration",
                    "train_pixel_R2",
                    "val_pixel_R2",
                    "val_pixel_RMSE",
                    "val_pixel_MAE",
                    "val_pixel_NRMSE"
                ]
            ].to_string(index=False)
        )

    print(f"\nOutput: {SUMMARY_ROOT}")

if __name__=="__main__":
    main()


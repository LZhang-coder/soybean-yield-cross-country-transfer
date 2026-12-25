# -*- coding: utf-8 -*-
"""
31_farm_bayes_optimize_models.py

主实验 Bayesian optimization：
1. 使用原 Argentina development；
2. 按 farm_group_id 固定划分 80% farms / 20% farms；
3. DL scaler 仅使用 train80 farms 拟合；
4. Bayesian optimization 只使用 train80 / val20；
5. DL / XGBoost 使用 val20 early stopping；
6. objective = farm-disjoint val20 pixel R2；
7. Argentina holdout / Brazil external 不参与调参。
"""
from pathlib import Path
from contextlib import nullcontext
from copy import deepcopy
import gc,json,time
import numpy as np
import pandas as pd
import torch
import optuna
from sklearn.model_selection import GroupShuffleSplit
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from utils.config_loader import CFG
from utils.io_utils import set_global_seed
from utils.metrics import regression_metrics
from models.factory import build_dl_model
from models.rf import build_rf
from models.xgboost_model import build_xgb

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
SPLIT_DIR.mkdir(parents=True,exist_ok=True)
SEARCH_ROOT.mkdir(parents=True,exist_ok=True)

# ============================================================
# 1. 指定需要Bayesian优化的模型
# ============================================================
MODELS_TO_TUNE=[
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
# RF很慢，需要时自己加入："M01_RF"

# 这里表示study目标总trial数，不是每次运行额外增加的数量
TARGET_TRIALS={
    "M01_RF":15,
    "M02_XGB":30,
    "M03_CNN":25,
    "M04_LSTM":25,
    "M05_Transformer":25,
    "M06_CNNTransformerEF":25,
    "M07_CNNLSTMEF":25,
    "M08_CNNTransformerLF":25,
    "M09_CNNLSTMLF":25,
    "M10_LSTMTransformerLF":25,
}

SEED=getattr(CFG,"SEED",212)
FARM_VAL_SIZE=0.20
REBUILD_FARM_SPLIT=False

BAYES_MAX_EPOCHS=180
BAYES_PATIENCE=18
MIN_DELTA=1e-8
XGB_PATIENCE=100

BATCH_SIZE=getattr(CFG,"BATCH_SIZE",2048)
PRED_BATCH_SIZE=getattr(CFG,"PRED_BATCH_SIZE",32768)
GRAD_CLIP=getattr(CFG,"GRAD_CLIP_NORM",5.0)
SCALER_CHUNK=20000
DL_MODELS=set(CFG.MODEL_ORDER[2:])

# ============================================================
# 2. 基础读取
# ============================================================
def load_original_selected():
    with open(CFG.SELECTED_HPARAMS_PATH,"r",encoding="utf-8") as f:
        return json.load(f)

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

# ============================================================
# 3. Farm-level 80/20划分
# ============================================================
def prepare_farm_split(idx):
    train_path=SPLIT_DIR/"train80_farm_indices.npy"
    val_path=SPLIT_DIR/"val20_farm_indices.npy"

    if train_path.exists() and val_path.exists() and not REBUILD_FARM_SPLIT:
        train_ids=np.load(train_path).astype(np.int64)
        val_ids=np.load(val_path).astype(np.int64)
        print("[Split] Existing farm-level split loaded.")
        return train_ids,val_ids

    dev_ids=np.load(CFG.DEV_INDICES_PATH).astype(np.int64)
    dev_meta=idx.iloc[dev_ids].copy()
    if "farm_group_id" not in dev_meta.columns:
        raise ValueError("farm_group_id not found")
    if dev_meta["farm_group_id"].isna().any():
        raise ValueError("farm_group_id contains missing values")

    groups=dev_meta["farm_group_id"].astype(str).to_numpy()
    splitter=GroupShuffleSplit(n_splits=1,test_size=FARM_VAL_SIZE,random_state=SEED)
    tr_pos,va_pos=next(splitter.split(np.zeros(len(dev_ids)),groups=groups))
    train_ids=np.sort(dev_ids[tr_pos].astype(np.int64))
    val_ids=np.sort(dev_ids[va_pos].astype(np.int64))

    train_farms=set(idx.iloc[train_ids]["farm_group_id"].astype(str))
    val_farms=set(idx.iloc[val_ids]["farm_group_id"].astype(str))
    if train_farms & val_farms:
        raise RuntimeError("Farm leakage between train80 and val20")
    if np.intersect1d(train_ids,val_ids).size:
        raise RuntimeError("Pixel overlap between train80 and val20")
    if len(train_ids)+len(val_ids)!=len(dev_ids):
        raise RuntimeError("Farm split does not reconstruct development set")

    hold_ids=np.load(CFG.HOLDOUT_INDICES_PATH).astype(np.int64)
    bra_ids=np.load(CFG.BRAZIL_INDICES_PATH).astype(np.int64)
    if np.intersect1d(dev_ids,hold_ids).size:
        raise RuntimeError("Development overlaps Argentina holdout")
    if np.intersect1d(dev_ids,bra_ids).size:
        raise RuntimeError("Development overlaps Brazil external")

    hold_farms=set(idx.iloc[hold_ids]["farm_group_id"].astype(str))
    if train_farms & hold_farms or val_farms & hold_farms:
        raise RuntimeError("Argentina holdout farm leakage detected")

    np.save(train_path,train_ids)
    np.save(val_path,val_ids)

    assignment=pd.DataFrame({
        "master_row":np.concatenate([train_ids,val_ids]),
        "split_role":["train80_farms"]*len(train_ids)+["val20_farms"]*len(val_ids)
    })
    assignment=assignment.merge(
        idx.reset_index().rename(columns={"index":"master_row"})[
            [c for c in ["master_row","sample_id","country","farm_group_id","farm_id","field_id","year"] if c in idx.columns or c=="master_row"]
        ],
        on="master_row",how="left"
    )
    assignment.to_parquet(SPLIT_DIR/"farm_80_20_assignment.parquet",index=False)

    summary={
        "seed":int(SEED),
        "split_unit":"farm_group_id",
        "requested_val_farm_fraction":FARM_VAL_SIZE,
        "development_pixels":int(len(dev_ids)),
        "development_farms":int(len(set(groups))),
        "train_pixels":int(len(train_ids)),
        "train_farms":int(len(train_farms)),
        "val_pixels":int(len(val_ids)),
        "val_farms":int(len(val_farms)),
        "train_pixel_fraction":float(len(train_ids)/len(dev_ids)),
        "val_pixel_fraction":float(len(val_ids)/len(dev_ids)),
        "Argentina_holdout_pixels":int(len(hold_ids)),
        "Brazil_external_pixels":int(len(bra_ids))
    }
    with open(SPLIT_DIR/"farm_split_summary.json","w",encoding="utf-8") as f:
        json.dump(summary,f,ensure_ascii=False,indent=2)

    print("="*80)
    print("FARM-LEVEL DEVELOPMENT SPLIT")
    print("="*80)
    print(f"Development : {len(dev_ids):,} pixels | {len(set(groups))} farms")
    print(f"Train80     : {len(train_ids):,} pixels | {len(train_farms)} farms")
    print(f"Val20       : {len(val_ids):,} pixels | {len(val_farms)} farms")
    print(f"Train pixel fraction = {len(train_ids)/len(dev_ids):.4f}")
    print(f"Val pixel fraction   = {len(val_ids)/len(dev_ids):.4f}")
    return train_ids,val_ids

# ============================================================
# 4. Training-farms-only z-score scaler
# ============================================================
def chan_update(n,mean,M2,bmean,bvar,bn):
    if bn==0:
        return n,mean,M2
    if n==0:
        return bn,bmean.copy(),bvar*bn
    delta=bmean-mean
    new_n=n+bn
    new_mean=mean+delta*(bn/new_n)
    new_M2=M2+bvar*bn+delta*delta*(n*bn/new_n)
    return new_n,new_mean,new_M2

def fit_scaler(train_ids,XT,XS):
    nt=0
    mt=np.zeros(XT.shape[2],dtype=np.float64)
    M2t=np.zeros_like(mt)
    ns=0
    ms=np.zeros(XS.shape[1],dtype=np.float64)
    M2s=np.zeros_like(ms)

    for s in range(0,len(train_ids),SCALER_CHUNK):
        q=train_ids[s:s+SCALER_CHUNK]
        bt=np.asarray(XT[q],dtype=np.float64)
        bs=np.asarray(XS[q],dtype=np.float64)

        bn_t=bt.shape[0]*bt.shape[1]
        nt,mt,M2t=chan_update(
            nt,mt,M2t,
            bt.mean(axis=(0,1)),
            bt.var(axis=(0,1)),
            bn_t
        )
        ns,ms,M2s=chan_update(
            ns,ms,M2s,
            bs.mean(axis=0),
            bs.var(axis=0),
            bs.shape[0]
        )
        print(f"[Scaler] {min(s+SCALER_CHUNK,len(train_ids)):,}/{len(train_ids):,}")

    st=np.sqrt(M2t/max(nt,1))
    ss=np.sqrt(M2s/max(ns,1))
    st[(~np.isfinite(st))|(st<1e-12)]=1.0
    ss[(~np.isfinite(ss))|(ss<1e-12)]=1.0

    scaler={
        "temporal_mean":mt.astype("float32"),
        "temporal_scale":st.astype("float32"),
        "static_mean":ms.astype("float32"),
        "static_scale":ss.astype("float32")
    }
    np.savez(SPLIT_DIR/"train80_farm_scaler.npz",**scaler)
    return scaler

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

# ============================================================
# 5. Bayesian搜索空间
#    以原CV最佳params为模板，只修改实际存在的参数
# ============================================================
def unique_int_choices(base,low=16,high=512):
    values=[]
    for scale in [0.5,0.75,1.0,1.5,2.0]:
        x=max(low,min(high,int(round(base*scale/8))*8))
        values.append(x)
    return sorted(set(values))

def suggest_params(trial,model_id,base_params):
    p=deepcopy(base_params)

    if model_id=="M01_RF":
        if "n_estimators" in p:
            p["n_estimators"]=trial.suggest_int("n_estimators",300,1200,step=100)
        if "max_depth" in p:
            p["max_depth"]=trial.suggest_categorical("max_depth",[None,10,15,20,30,40])
        if "min_samples_split" in p:
            p["min_samples_split"]=trial.suggest_categorical("min_samples_split",[2,4,6,10])
        if "min_samples_leaf" in p:
            p["min_samples_leaf"]=trial.suggest_categorical("min_samples_leaf",[1,2,4,8])
        if "max_features" in p:
            p["max_features"]=trial.suggest_categorical("max_features",["sqrt","log2",0.3,0.5,0.7,1.0])
        trial.set_user_attr("resolved_params",p)
        return p

    if model_id=="M02_XGB":
        if "learning_rate" in p:
            p["learning_rate"]=trial.suggest_float("learning_rate",0.005,0.15,log=True)
        if "max_depth" in p:
            p["max_depth"]=trial.suggest_int("max_depth",3,10)
        if "min_child_weight" in p:
            p["min_child_weight"]=trial.suggest_float("min_child_weight",0.5,15.0,log=True)
        if "subsample" in p:
            p["subsample"]=trial.suggest_float("subsample",0.55,1.0)
        if "colsample_bytree" in p:
            p["colsample_bytree"]=trial.suggest_float("colsample_bytree",0.55,1.0)
        if "reg_alpha" in p:
            p["reg_alpha"]=trial.suggest_float("reg_alpha",1e-8,10.0,log=True)
        if "reg_lambda" in p:
            p["reg_lambda"]=trial.suggest_float("reg_lambda",1e-3,30.0,log=True)
        if "gamma" in p:
            p["gamma"]=trial.suggest_float("gamma",0.0,5.0)
        p["n_estimators"]=5000
        trial.set_user_attr("resolved_params",p)
        return p

    # DL
    for key,value in list(p.items()):
        lk=key.lower()

        if isinstance(value,bool) or value is None:
            continue

        if lk in {"lr","learning_rate"} and isinstance(value,(int,float)):
            lo=max(1e-5,float(value)*0.20)
            hi=min(5e-3,float(value)*5.0)
            if hi>lo:
                p[key]=trial.suggest_float(key,lo,hi,log=True)

        elif "weight_decay" in lk and isinstance(value,(int,float)):
            p[key]=trial.suggest_float(key,1e-7,1e-2,log=True)

        elif "dropout" in lk and isinstance(value,(int,float)):
            lo=max(0.02,float(value)-0.20)
            hi=min(0.60,float(value)+0.20)
            if hi>lo:
                p[key]=trial.suggest_float(key,lo,hi)

        elif "kernel" in lk and isinstance(value,int):
            p[key]=trial.suggest_categorical(key,[3,5,7])

        elif any(x in lk for x in ["num_layers","n_layers"]) or lk.endswith("_layers"):
            if isinstance(value,int):
                choices=sorted(set([max(1,value-1),value,min(4,value+1)]))
                p[key]=trial.suggest_categorical(key,choices)

        elif any(x in lk for x in ["nhead","num_heads","n_heads","attention_heads","heads"]) and isinstance(value,int):
            p[key]=trial.suggest_categorical(key,[1,2,4,8])

        elif any(x in lk for x in [
            "hidden_dim","hidden_size","lstm_hidden","cnn_hidden",
            "static_hidden","fusion_hidden","d_model","model_dim",
            "transformer_dim","dim_feedforward","feedforward_dim","ff_dim"
        ]) and isinstance(value,int):
            p[key]=trial.suggest_categorical(key,unique_int_choices(value))

        elif "channel" in lk and isinstance(value,int):
            p[key]=trial.suggest_categorical(key,unique_int_choices(value))

        elif ("channel" in lk or "hidden" in lk) and isinstance(value,list) and value and all(isinstance(x,int) for x in value):
            scale=trial.suggest_categorical(f"{key}__scale",[0.5,0.75,1.0,1.5,2.0])
            p[key]=[max(8,int(round(x*scale/8))*8) for x in value]

    # Transformer维度与head数兼容
    dim_keys=[k for k in p if any(x in k.lower() for x in ["d_model","model_dim","transformer_dim"])]
    head_keys=[k for k in p if any(x in k.lower() for x in ["nhead","num_heads","n_heads","attention_heads","heads"])]
    if dim_keys and head_keys:
        for dk in dim_keys:
            if not isinstance(p[dk],int):
                continue
            d=int(p[dk])
            for hk in head_keys:
                if not isinstance(p[hk],int):
                    continue
                h=int(p[hk])
                if d%h!=0:
                    valid=[x for x in [8,4,2,1] if d%x==0]
                    p[hk]=valid[0]

    trial.set_user_attr("resolved_params",p)
    return p

# ============================================================
# 6. DL trial训练与farm-val评价
# ============================================================
@torch.no_grad()
def eval_dl(model,ids,XT,XS,Y,scaler,device):
    model.eval()
    sse=0.0
    sy=0.0
    sy2=0.0
    n=0

    for s in range(0,len(ids),PRED_BATCH_SIZE):
        q=ids[s:s+PRED_BATCH_SIZE]
        xt,xs=scale_batch(q,XT,XS,scaler)
        y=np.asarray(Y[q],dtype=np.float32)

        xt=torch.from_numpy(xt).to(device,non_blocking=True)
        xs=torch.from_numpy(xs).to(device,non_blocking=True)
        yt=torch.from_numpy(y).to(device,non_blocking=True)

        pred=model(xt,xs)  # FP32 validation
        err=pred.float()-yt.float()

        if not torch.isfinite(err).all():
            raise FloatingPointError("DL validation contains NaN/Inf")

        sse+=float((err**2).sum().cpu())
        sy+=float(yt.sum().cpu())
        sy2+=float((yt**2).sum().cpu())
        n+=len(q)

    mse=sse/max(n,1)
    sst=sy2-(sy*sy/max(n,1))
    r2=1.0-sse/sst if sst>1e-12 else float("nan")
    return mse,r2

def train_dl_trial(model,params,train_ids,val_ids,XT,XS,Y,scaler,trial):
    set_global_seed(SEED)
    device=get_device()
    dtype=get_amp_dtype(device)
    gs=get_grad_scaler(device,dtype)
    model=model.to(device)

    lr=params.get("lr",params.get("learning_rate"))
    if lr is None:
        raise KeyError("DL params must contain lr or learning_rate")

    opt=torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(params.get("weight_decay",0.0))
    )

    rng=np.random.default_rng(SEED)
    best_mse=np.inf
    best_r2=-np.inf
    best_epoch=0
    bad=0

    for epoch in range(1,BAYES_MAX_EPOCHS+1):
        model.train()
        order=np.arange(len(train_ids),dtype=np.int64)
        rng.shuffle(order)

        for s in range(0,len(order),BATCH_SIZE):
            q=train_ids[order[s:s+BATCH_SIZE]]
            xt,xs=scale_batch(q,XT,XS,scaler)
            y=np.asarray(Y[q],dtype=np.float32)

            xt=torch.from_numpy(xt).to(device,non_blocking=True)
            xs=torch.from_numpy(xs).to(device,non_blocking=True)
            yt=torch.from_numpy(y).to(device,non_blocking=True)

            opt.zero_grad(set_to_none=True)
            ctx=torch.amp.autocast(device_type="cuda",dtype=dtype) if device.type=="cuda" and dtype is not None else nullcontext()

            with ctx:
                pred=model(xt,xs)
                loss=((pred-yt)**2).mean()

            if not torch.isfinite(loss):
                raise FloatingPointError("DL training loss contains NaN/Inf")

            gs.scale(loss).backward()
            gs.unscale_(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP,
                error_if_nonfinite=True
            )
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(
                    f"Non-finite gradient norm: {float(grad_norm.detach().cpu())}"
                )
            gs.step(opt)
            gs.update()

        val_mse,val_r2=eval_dl(model,val_ids,XT,XS,Y,scaler,device)
        trial.report(float(val_r2),step=epoch)

        if trial.should_prune():
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise optuna.TrialPruned()

        if val_mse<best_mse-MIN_DELTA:
            best_mse=val_mse
            best_r2=val_r2
            best_epoch=epoch
            bad=0
        else:
            bad+=1
            if bad>=BAYES_PATIENCE:
                break

    trial.set_user_attr("best_epoch",int(best_epoch))
    trial.set_user_attr("best_val_MSE",float(best_mse))
    trial.set_user_attr("best_val_R2",float(best_r2))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return float(best_r2)

# ============================================================
# 7. XGBoost GPU/CPU fallback
# ============================================================
def fit_xgb(params,xtr,ytr,xva,yva):
    model=build_xgb(params,early_stopping_rounds=XGB_PATIENCE)
    try:
        try:
            model.fit(xtr,ytr,eval_set=[(xva,yva)],verbose=False)
        except TypeError:
            model.fit(xtr,ytr,eval_set=[(xva,yva)])
        return model
    except Exception as e:
        if "cuda" not in str(e).lower() and "gpu" not in str(e).lower():
            raise
        print(f"[XGB] GPU failed, fallback CPU: {e}")
        old=CFG.XGB_USE_GPU
        try:
            CFG.XGB_USE_GPU=False
            model=build_xgb(params,early_stopping_rounds=XGB_PATIENCE)
            try:
                model.fit(xtr,ytr,eval_set=[(xva,yva)],verbose=False)
            except TypeError:
                model.fit(xtr,ytr,eval_set=[(xva,yva)])
        finally:
            CFG.XGB_USE_GPU=old
        return model

# ============================================================
# 8. Main Bayesian optimization
# ============================================================
def main():
    set_global_seed(SEED)

    idx=pd.read_parquet(INDEX_PATH).reset_index(drop=True)
    Y=np.load(Y_PATH,mmap_mode="r")
    XT=np.load(XT_PATH,mmap_mode="r")
    XS=np.load(XS_PATH,mmap_mode="r")
    XB=np.load(XB_PATH,mmap_mode="r")

    train_ids,val_ids=prepare_farm_split(idx)

    scaler_path=SPLIT_DIR/"train80_farm_scaler.npz"
    if scaler_path.exists() and not REBUILD_FARM_SPLIT:
        scaler=load_scaler()
        print("[Scaler] Existing training-farm scaler loaded.")
    else:
        scaler=fit_scaler(train_ids,XT,XS)

    # scaler QC
    for name,ids in [("train80",train_ids),("val20",val_ids)]:
        max_t=0.0
        max_s=0.0
        nonfinite=0

        for s in range(0,len(ids),SCALER_CHUNK):
            q=ids[s:s+SCALER_CHUNK]
            xt,xs=scale_batch(q,XT,XS,scaler)
            max_t=max(max_t,float(np.max(np.abs(xt))))
            max_s=max(max_s,float(np.max(np.abs(xs))))
            nonfinite+=int((~np.isfinite(xt)).sum()+(~np.isfinite(xs)).sum())

        print(f"[Scaler audit] {name}: max|z| temporal={max_t:.3f}, static={max_s:.3f}, nonfinite={nonfinite}")

    original=load_original_selected()
    best_all={}

    for model_id in MODELS_TO_TUNE:
        if model_id not in CFG.MODEL_ORDER:
            raise ValueError(f"Unknown model_id: {model_id}")
        if model_id not in original:
            raise KeyError(f"{model_id} missing from original selected parameters")

        out=SEARCH_ROOT/model_id
        out.mkdir(parents=True,exist_ok=True)
        base=original[model_id]["params"]

        print("\n"+"="*100)
        print(f"FARM BAYES | {model_id} | {CFG.MODEL_DISPLAY_NAMES[model_id]}")
        print("="*100)

        if model_id in {"M01_RF","M02_XGB"}:
            print("[Load tabular train/validation]")
            xtr=np.asarray(XB[train_ids],dtype=np.float32)
            ytr=np.asarray(Y[train_ids],dtype=np.float32)
            xva=np.asarray(XB[val_ids],dtype=np.float32)
            yva=np.asarray(Y[val_ids],dtype=np.float32)
        else:
            xtr=ytr=xva=yva=None

        def objective(trial):
            t0=time.time()
            params=suggest_params(trial,model_id,base)

            try:
                if model_id=="M01_RF":
                    model=build_rf(params)
                    model.fit(xtr,ytr)
                    pred=np.asarray(model.predict(xva),dtype=np.float32)
                    r2=float(regression_metrics(yva,pred)["R2"])
                    trial.set_user_attr("seconds",float(time.time()-t0))
                    del model,pred
                    gc.collect()
                    return r2

                if model_id=="M02_XGB":
                    model=fit_xgb(params,xtr,ytr,xva,yva)
                    pred=np.asarray(model.predict(xva),dtype=np.float32)
                    r2=float(regression_metrics(yva,pred)["R2"])
                    bi=getattr(model,"best_iteration",None)
                    trial.set_user_attr("best_iteration",None if bi is None else int(bi))
                    trial.set_user_attr("seconds",float(time.time()-t0))
                    del model,pred
                    gc.collect()
                    return r2

                model=build_dl_model(model_id,params)
                r2=train_dl_trial(
                    model,params,train_ids,val_ids,
                    XT,XS,Y,scaler,trial
                )
                trial.set_user_attr("seconds",float(time.time()-t0))
                return r2


            except FloatingPointError as e:

                # 某些Bayesian候选参数会造成训练数值不稳定。

                # 这是无效超参数组合，应prune当前trial，而不是终止整个study。

                trial.set_user_attr("prune_reason", f"nonfinite_training: {str(e)}")

                print(f"[PRUNE] {model_id} trial={trial.number}: {e}")
                try:

                    del model
                except Exception:

                    pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise optuna.TrialPruned(str(e))

            except RuntimeError as e:
                text = str(e).lower()
                prune_keywords = [
                    "out of memory",
                    "divisible",
                    "shape",
                    "size mismatch",
                    "non-finite",
                    "nonfinite",
                    "nan",
                    "inf"
                ]

                if any(k in text for k in prune_keywords):
                    trial.set_user_attr("prune_reason", f"runtime_instability: {str(e)}")
                    print(f"[PRUNE] {model_id} trial={trial.number}: {e}")
                    try:
                        del model
                    except Exception:
                        pass
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise optuna.TrialPruned(str(e))

                raise

            except ValueError as e:
                text = str(e).lower()
                prune_keywords = [
                    "divisible",
                    "shape",
                    "dimension",
                    "nan",
                    "inf"
                ]
                if any(k in text for k in prune_keywords):
                    trial.set_user_attr("prune_reason", f"invalid_configuration: {str(e)}")
                    print(f"[PRUNE] {model_id} trial={trial.number}: {e}")
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise optuna.TrialPruned(str(e))

                raise

        db_path=(out/"optuna_study.db").as_posix()

        study=optuna.create_study(
            study_name=f"{model_id}_farm_bayes",
            storage=f"sqlite:///{db_path}",
            load_if_exists=True,
            direction="maximize",
            sampler=TPESampler(
                seed=SEED,
                n_startup_trials=5,
                multivariate=True
            ),
            pruner=MedianPruner(
                n_startup_trials=5,
                n_warmup_steps=10,
                interval_steps=1
            )
        )

        target=TARGET_TRIALS[model_id]
        existing=len(study.trials)
        remaining=max(0,target-existing)

        print(f"Existing trials : {existing}")
        print(f"Target trials   : {target}")
        print(f"Trials to run   : {remaining}")

        if remaining>0:
            study.optimize(
                objective,
                n_trials=remaining,
                gc_after_trial=True,
                show_progress_bar=True
            )

        complete=[
            t for t in study.trials
            if t.state==optuna.trial.TrialState.COMPLETE
        ]

        if not complete:
            raise RuntimeError(f"No completed trial for {model_id}")

        best=study.best_trial
        resolved=best.user_attrs.get("resolved_params",base)

        record={
            "model_id":model_id,
            "model_name":CFG.MODEL_DISPLAY_NAMES[model_id],
            "optimization_split":"Argentina development farm-disjoint 80/20",
            "objective":"val20 unseen-farm pixel R2",
            "best_R2":float(best.value),
            "best_trial":int(best.number),
            "best_epoch":best.user_attrs.get("best_epoch"),
            "best_iteration":best.user_attrs.get("best_iteration"),
            "params":resolved,
            "original_CV_params":base
        }

        with open(out/"best_params.json","w",encoding="utf-8") as f:
            json.dump(record,f,ensure_ascii=False,indent=2)

        study.trials_dataframe().to_csv(
            out/"all_trials.csv",
            index=False,
            encoding="utf-8-sig"
        )

        best_all[model_id]=record

        print(f"BEST unseen-farm val R2 = {best.value:.6f}")
        print(json.dumps(resolved,ensure_ascii=False,indent=2))

        if model_id in {"M01_RF","M02_XGB"}:
            del xtr,ytr,xva,yva
            gc.collect()

    with open(SEARCH_ROOT/"best_params_all.json","w",encoding="utf-8") as f:
        json.dump(best_all,f,ensure_ascii=False,indent=2)

    summary=[]
    for model_id,r in best_all.items():
        summary.append({
            "model_id":model_id,
            "model_name":r["model_name"],
            "best_val_R2":r["best_R2"],
            "best_trial":r["best_trial"],
            "best_epoch":r["best_epoch"],
            "best_iteration":r["best_iteration"]
        })

    pd.DataFrame(summary).sort_values(
        "best_val_R2",
        ascending=False
    ).to_csv(
        SEARCH_ROOT/"farm_bayes_best_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nBayesian search complete: {SEARCH_ROOT}")

if __name__=="__main__":
    main()


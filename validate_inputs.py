# -*- coding: utf-8 -*-
"""
08_validate_model_inputs.py
最终模型输入一致性检查。
"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SOYBEAN_PROJECT_ROOT", Path(__file__).resolve().parent)).resolve()
INDEX = ROOT/"03_processed"/"00_index"/"sample_index.parquet"
Y = ROOT/"03_processed"/"00_index"/"y.npy"
DIR = ROOT/"03_processed"/"05_model_inputs"

def check_finite_chunked(arr,name,chunk=100000):
    for s in range(0,arr.shape[0],chunk):
        e=min(s+chunk,arr.shape[0])
        if not np.isfinite(arr[s:e]).all():
            raise ValueError(f"{name} contains NaN/Inf in rows {s}:{e}")

def main():
    idx=pd.read_parquet(INDEX)
    y=np.load(Y,mmap_mode="r")
    xt=np.load(DIR/"X_temporal.npy",mmap_mode="r")
    xs=np.load(DIR/"X_static.npy",mmap_mode="r")
    xb=np.load(DIR/"X_tabular.npy",mmap_mode="r")
    n=len(idx)
    assert y.shape==(n,), y.shape
    assert xt.shape==(n,20,24), xt.shape
    assert xs.shape==(n,20), xs.shape
    assert xb.shape==(n,500), xb.shape
    check_finite_chunked(y,"y")
    check_finite_chunked(xt,"X_temporal")
    check_finite_chunked(xs,"X_static")
    check_finite_chunked(xb,"X_tabular")
    probe=np.unique(np.linspace(0,n-1,50,dtype=int))
    rebuilt=np.concatenate([np.asarray(xt[probe]).reshape(len(probe),480),np.asarray(xs[probe])],axis=1)
    if not np.allclose(rebuilt,np.asarray(xb[probe]),rtol=1e-6,atol=1e-6):
        raise ValueError("X_tabular does not match temporal+static ordering")
    report={
        "status":"PASS","n_samples":n,"n_fields":int(idx["field_id"].nunique()),
        "countries":idx["country"].value_counts().to_dict(),
        "X_temporal_shape":list(xt.shape),"X_static_shape":list(xs.shape),
        "X_tabular_shape":list(xb.shape),"y_shape":list(y.shape),
        "no_nan_inf":True,"tabular_order_verified":True
    }
    with open(DIR/"MODEL_INPUT_QC.json","w",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()


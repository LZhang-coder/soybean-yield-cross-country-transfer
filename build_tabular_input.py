# -*- coding: utf-8 -*-
"""
07_build_tabular_input.py
X_temporal [N,20,24] flatten -> 480
+ X_static [N,20]
= X_tabular [N,500]

主训练文件使用 .npy(memmap)，只导出1000行 preview CSV。
"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SOYBEAN_PROJECT_ROOT", Path(__file__).resolve().parent)).resolve()
INDEX = ROOT/"03_processed"/"00_index"/"sample_index.parquet"
IN_DIR = ROOT/"03_processed"/"05_model_inputs"
XTEMP = IN_DIR/"X_temporal.npy"
XSTATIC = IN_DIR/"X_static.npy"
OUT = IN_DIR
CHUNK = 20000

TEMPORAL_FEATURES = ["B1","B2","B3","B4","B5","B6","B7","B8","B8A","B9","B11","B12",
                     "NDVI","EVI","GNDVI","NDRE","GCVI","SAVI","NDWI","LSWI",
                     "Temp_mean","Temp_max","Temp_min","Total_prec"]
STATIC_FEATURES = ["CEC_0_30","CEC_0_100","CoarseFragments_0_30","CoarseFragments_0_100",
                   "Clay_0_30","Clay_0_100","Nitrogen_0_30","Nitrogen_0_100",
                   "pH_0_30","pH_0_100","Sand_0_30","Sand_0_100",
                   "Silt_0_30","Silt_0_100","SOC_0_30","SOC_0_100",
                   "Elevation","Slope","Aspect","Curvature"]
TABULAR_FEATURES = [f"T{t:02d}_{feat}" for t in range(1,21) for feat in TEMPORAL_FEATURES] + STATIC_FEATURES

def main():
    idx = pd.read_parquet(INDEX,columns=["sample_id"])
    xt = np.load(XTEMP,mmap_mode="r")
    xs = np.load(XSTATIC,mmap_mode="r")
    n = len(idx)
    if xt.shape != (n,20,24): raise ValueError(f"Temporal shape mismatch: {xt.shape}")
    if xs.shape != (n,20): raise ValueError(f"Static shape mismatch: {xs.shape}")
    out_path = OUT/"X_tabular.npy"
    xout = np.lib.format.open_memmap(out_path,mode="w+",dtype="float32",shape=(n,500))
    for s in range(0,n,CHUNK):
        e = min(s+CHUNK,n)
        xout[s:e,:480] = np.asarray(xt[s:e]).reshape(e-s,480)
        xout[s:e,480:] = xs[s:e]
        print(f"[Tabular] {e:,}/{n:,}")
    xout.flush(); del xout
    xcheck = np.load(out_path,mmap_mode="r")
    if not np.isfinite(xcheck).all(): raise ValueError("X_tabular contains NaN/Inf")
    with open(OUT/"tabular_feature_names.json","w",encoding="utf-8") as f:
        json.dump(TABULAR_FEATURES,f,ensure_ascii=False,indent=2)
    rows = min(1000,n)
    preview = pd.DataFrame(np.asarray(xcheck[:rows]),columns=TABULAR_FEATURES)
    preview.insert(0,"sample_id",idx.iloc[:rows]["sample_id"].to_numpy())
    preview.to_csv(OUT/"X_tabular_preview.csv",index=False)
    size_gib = out_path.stat().st_size/1024**3
    with open(OUT/"tabular_summary.json","w",encoding="utf-8") as f:
        json.dump({"shape":[n,500],"dtype":"float32","file_size_GiB":round(size_gib,3),"feature_count":500},f,ensure_ascii=False,indent=2)
    print(f"PASS: X_tabular = {xcheck.shape}, {size_gib:.2f} GiB")

if __name__=="__main__": main()


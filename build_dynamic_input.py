# -*- coding: utf-8 -*-
"""
05_build_dynamic_input.py
S2 [N,20,20] + Weather [N,20,4] -> X_temporal [N,20,24]
不做标准化，不改变 sample 顺序。
"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SOYBEAN_PROJECT_ROOT", Path(__file__).resolve().parent)).resolve()
INDEX = ROOT/"03_processed"/"00_index"/"sample_index.parquet"
S2 = ROOT/"03_processed"/"01_s2"/"X_s2_temporal.npy"
WEATHER = ROOT/"03_processed"/"02_weather"/"X_weather_temporal.npy"
OUT = ROOT/"03_processed"/"05_model_inputs"
OUT.mkdir(parents=True, exist_ok=True)

S2_FEATURES = ["B1","B2","B3","B4","B5","B6","B7","B8","B8A","B9","B11","B12",
               "NDVI","EVI","GNDVI","NDRE","GCVI","SAVI","NDWI","LSWI"]
WEATHER_FEATURES = ["Temp_mean","Temp_max","Temp_min","Total_prec"]
TEMPORAL_FEATURES = S2_FEATURES + WEATHER_FEATURES
CHUNK = 50000

def main():
    idx = pd.read_parquet(INDEX, columns=["sample_id"])
    xs2 = np.load(S2, mmap_mode="r")
    xw = np.load(WEATHER, mmap_mode="r")
    n = len(idx)
    if xs2.shape != (n,20,20): raise ValueError(f"S2 shape mismatch: {xs2.shape}, expected {(n,20,20)}")
    if xw.shape != (n,20,4): raise ValueError(f"Weather shape mismatch: {xw.shape}, expected {(n,20,4)}")
    out_path = OUT/"X_temporal.npy"
    xout = np.lib.format.open_memmap(out_path, mode="w+", dtype="float32", shape=(n,20,24))
    for s in range(0,n,CHUNK):
        e = min(s+CHUNK,n)
        xout[s:e,:,:20] = xs2[s:e]
        xout[s:e,:,20:] = xw[s:e]
        print(f"[Dynamic] {e:,}/{n:,}")
    xout.flush(); del xout
    xcheck = np.load(out_path, mmap_mode="r")
    if not np.isfinite(xcheck).all(): raise ValueError("X_temporal contains NaN/Inf")
    with open(OUT/"temporal_feature_names.json","w",encoding="utf-8") as f:
        json.dump(TEMPORAL_FEATURES,f,ensure_ascii=False,indent=2)
    rows = min(1000,n)
    flat = np.asarray(xcheck[:rows]).reshape(rows,-1)
    names = [f"T{t:02d}_{feat}" for t in range(1,21) for feat in TEMPORAL_FEATURES]
    preview = pd.DataFrame(flat,columns=names)
    preview.insert(0,"sample_id",idx.iloc[:rows]["sample_id"].to_numpy())
    preview.to_csv(OUT/"X_temporal_preview.csv",index=False)
    with open(OUT/"dynamic_summary.json","w",encoding="utf-8") as f:
        json.dump({"shape":[n,20,24],"dtype":"float32","features_per_timestep":TEMPORAL_FEATURES},f,ensure_ascii=False,indent=2)
    print(f"PASS: X_temporal = {xcheck.shape}")

if __name__=="__main__": main()


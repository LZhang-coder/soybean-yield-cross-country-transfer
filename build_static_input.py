# -*- coding: utf-8 -*-
"""
06_build_static_input.py
Soil [N,16] + Topography [N,4] -> X_static [N,20]
不做标准化，不改变 sample 顺序。
"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SOYBEAN_PROJECT_ROOT", Path(__file__).resolve().parent)).resolve()
INDEX = ROOT/"03_processed"/"00_index"/"sample_index.parquet"
SOIL = ROOT/"03_processed"/"03_soil"/"X_soil_static.npy"
TOPO = ROOT/"03_processed"/"04_topography"/"X_topography_static.npy"
OUT = ROOT/"03_processed"/"05_model_inputs"
OUT.mkdir(parents=True, exist_ok=True)

SOIL_FEATURES = ["CEC_0_30","CEC_0_100","CoarseFragments_0_30","CoarseFragments_0_100",
                 "Clay_0_30","Clay_0_100","Nitrogen_0_30","Nitrogen_0_100",
                 "pH_0_30","pH_0_100","Sand_0_30","Sand_0_100",
                 "Silt_0_30","Silt_0_100","SOC_0_30","SOC_0_100"]
TOPO_FEATURES = ["Elevation","Slope","Aspect","Curvature"]
STATIC_FEATURES = SOIL_FEATURES + TOPO_FEATURES
CHUNK = 100000

def main():
    idx = pd.read_parquet(INDEX, columns=["sample_id"])
    xs = np.load(SOIL,mmap_mode="r")
    xt = np.load(TOPO,mmap_mode="r")
    n = len(idx)
    if xs.shape != (n,16): raise ValueError(f"Soil shape mismatch: {xs.shape}, expected {(n,16)}")
    if xt.shape != (n,4): raise ValueError(f"Topography shape mismatch: {xt.shape}, expected {(n,4)}")
    out_path = OUT/"X_static.npy"
    xout = np.lib.format.open_memmap(out_path,mode="w+",dtype="float32",shape=(n,20))
    for s in range(0,n,CHUNK):
        e = min(s+CHUNK,n)
        xout[s:e,:16] = xs[s:e]
        xout[s:e,16:] = xt[s:e]
        print(f"[Static] {e:,}/{n:,}")
    xout.flush(); del xout
    xcheck = np.load(out_path,mmap_mode="r")
    if not np.isfinite(xcheck).all(): raise ValueError("X_static contains NaN/Inf")
    with open(OUT/"static_feature_names.json","w",encoding="utf-8") as f:
        json.dump(STATIC_FEATURES,f,ensure_ascii=False,indent=2)
    rows = min(1000,n)
    preview = pd.DataFrame(np.asarray(xcheck[:rows]),columns=STATIC_FEATURES)
    preview.insert(0,"sample_id",idx.iloc[:rows]["sample_id"].to_numpy())
    preview.to_csv(OUT/"X_static_preview.csv",index=False)
    with open(OUT/"static_summary.json","w",encoding="utf-8") as f:
        json.dump({"shape":[n,20],"dtype":"float32","features":STATIC_FEATURES},f,ensure_ascii=False,indent=2)
    print(f"PASS: X_static = {xcheck.shape}")

if __name__=="__main__": main()


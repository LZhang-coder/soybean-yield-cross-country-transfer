# -*- coding: utf-8 -*-
from utils.config_loader import CFG

def build_xgb(p,early_stopping_rounds=None):
    import xgboost as xgb
    from xgboost import XGBRegressor
    major=int(xgb.__version__.split('.')[0])
    kw=dict(objective="reg:squarederror",random_state=CFG.SEED,n_jobs=CFG.XGB_N_JOBS,**p)
    if CFG.XGB_USE_GPU:
        if major>=2: kw.update(tree_method="hist",device="cuda")
        else: kw.update(tree_method="gpu_hist",predictor="gpu_predictor")
    else: kw.update(tree_method="hist")
    if early_stopping_rounds is not None: kw["early_stopping_rounds"]=early_stopping_rounds
    return XGBRegressor(**kw)


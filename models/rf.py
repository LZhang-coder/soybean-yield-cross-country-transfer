# -*- coding: utf-8 -*-
from sklearn.ensemble import RandomForestRegressor
from utils.config_loader import CFG

def build_rf(p):
    return RandomForestRegressor(random_state=CFG.SEED,n_jobs=CFG.RF_N_JOBS,bootstrap=True,**p)


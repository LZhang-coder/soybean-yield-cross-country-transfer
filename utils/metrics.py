# -*- coding: utf-8 -*-
import numpy as np
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error

def regression_metrics(y_true,y_pred):
    y_true=np.asarray(y_true,dtype=np.float64); y_pred=np.asarray(y_pred,dtype=np.float64)
    rmse=float(np.sqrt(mean_squared_error(y_true,y_pred))); mae=float(mean_absolute_error(y_true,y_pred))
    r2=float(r2_score(y_true,y_pred)); mean_y=float(np.mean(y_true))
    nrmse=float(rmse/mean_y*100.0) if mean_y!=0 else np.nan
    return {"R2":r2,"RMSE":rmse,"MAE":mae,"NRMSE":nrmse,"N":int(len(y_true)),"MeanObserved":mean_y}


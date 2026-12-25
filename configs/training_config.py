# -*- coding: utf-8 -*-
"""YieldSAT soybean | 统一训练配置。只保存配置，不执行训练。"""
from pathlib import Path
import os

PROJECT_ROOT=Path(os.environ.get("SOYBEAN_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
MODELING_ROOT=PROJECT_ROOT/"Modeling"
RESULTS_ROOT=PROJECT_ROOT/"05_model_results"
DATA_ROOT=PROJECT_ROOT/"03_processed"
SPLIT_ROOT=PROJECT_ROOT/"04_splits"
SCALER_ROOT=RESULTS_ROOT/"00_scalers"
SUMMARY_ROOT=RESULTS_ROOT/"00_summary"
INDEX_PATH=DATA_ROOT/"00_index"/"sample_index.parquet"
Y_PATH=DATA_ROOT/"00_index"/"y.npy"
X_TEMPORAL_PATH=DATA_ROOT/"05_model_inputs"/"X_temporal.npy"
X_STATIC_PATH=DATA_ROOT/"05_model_inputs"/"X_static.npy"
X_TABULAR_PATH=DATA_ROOT/"05_model_inputs"/"X_tabular.npy"
DEV_INDICES_PATH=SPLIT_ROOT/"argentina_development_indices.npy"
HOLDOUT_INDICES_PATH=SPLIT_ROOT/"argentina_holdout_indices.npy"
BRAZIL_INDICES_PATH=SPLIT_ROOT/"brazil_external_indices.npy"
CV_FOLDS_PATH=SPLIT_ROOT/"Argentina_development_cv_folds.parquet"
SELECTED_HPARAMS_PATH=SUMMARY_ROOT/"selected_hyperparameters.json"

SEED=42
N_TIMESTEPS=20
N_DYNAMIC=24
N_STATIC=20
N_TABULAR=500
N_CV_FOLDS=5
NRMSE_MODE="mean_observed"
METRICS=["R2","RMSE","MAE","NRMSE"]
WEIGHT_MODES=["unweighted","field_balanced"]
BOOTSTRAP_N=1000
BOOTSTRAP_SEED=2026

DEVICE="cuda"
USE_AMP=True
BATCH_SIZE=4096
PRED_BATCH_SIZE=8192
CV_MAX_EPOCHS=50
CV_PATIENCE=8
GRAD_CLIP_NORM=5.0
DL_NUM_THREADS=4
RF_N_JOBS=-1
XGB_N_JOBS=8
XGB_USE_GPU=True
SAVE_CV_MODELS=False
FORCE_CV=False
FORCE_FINAL=False

MODEL_ORDER=[
    "M01_RF","M02_XGB","M03_CNN","M04_LSTM","M05_Transformer",
    "M06_CNNTransformerEF","M07_CNNLSTMEF","M08_CNNTransformerLF",
    "M09_CNNLSTMLF","M10_LSTMTransformerLF"
]
MODEL_DISPLAY_NAMES={
    "M01_RF":"Random Forest","M02_XGB":"XGBoost","M03_CNN":"1D-CNN",
    "M04_LSTM":"LSTM","M05_Transformer":"Transformer",
    "M06_CNNTransformerEF":"CNN-Transformer-EF","M07_CNNLSTMEF":"CNN-LSTM-EF",
    "M08_CNNTransformerLF":"CNN-Transformer-LF","M09_CNNLSTMLF":"CNN-LSTM-LF",
    "M10_LSTMTransformerLF":"LSTM-Transformer-LF"
}

HYPERPARAM_GRIDS={
    "M01_RF":[
        # {"n_estimators":300,"max_depth":20,"min_samples_leaf":2,"max_features":"sqrt","max_samples":0.30},
        # {"n_estimators":400,"max_depth":28,"min_samples_leaf":2,"max_features":0.35,"max_samples":0.30},
        {"n_estimators":500,"max_depth":None,"min_samples_leaf":3,"max_features":0.50,"max_samples":0.25}],
    "M02_XGB":[
        # {"n_estimators":1800,"max_depth":8,"learning_rate":0.05,"subsample":0.80,"colsample_bytree":0.80,"min_child_weight":5,"reg_lambda":1.0},
        {"n_estimators":2200,"max_depth":10,"learning_rate":0.035,"subsample":0.85,"colsample_bytree":0.80,"min_child_weight":8,"reg_lambda":2.0}],
        # {"n_estimators":1500,"max_depth":7,"learning_rate":0.06,"subsample":0.80,"colsample_bytree":0.90,"min_child_weight":3,"reg_lambda":1.5}
    "M03_CNN":[
        {"cnn_channels":[64,128],"kernel_size":3,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.20,"lr":1e-3,"weight_decay":1e-4},
        {"cnn_channels":[96,192],"kernel_size":3,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.25,"lr":7e-4,"weight_decay":1e-4}],
    "M04_LSTM":[
        {"hidden_size":128,"num_layers":2,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.20,"lr":1e-3,"weight_decay":1e-4},
        {"hidden_size":192,"num_layers":2,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.25,"lr":7e-4,"weight_decay":1e-4}],
    "M05_Transformer":[
        {"d_model":128,"nhead":4,"num_layers":2,"dim_ff":256,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.15,"lr":8e-4,"weight_decay":1e-4},
        {"d_model":192,"nhead":6,"num_layers":2,"dim_ff":384,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.20,"lr":6e-4,"weight_decay":1e-4}],
    "M06_CNNTransformerEF":[
        {"cnn_channels":128,"kernel_size":3,"d_model":128,"nhead":4,"num_layers":2,"dim_ff":256,"dropout":0.15,"lr":8e-4,"weight_decay":1e-4},
        {"cnn_channels":192,"kernel_size":3,"d_model":192,"nhead":6,"num_layers":2,"dim_ff":384,"dropout":0.20,"lr":6e-4,"weight_decay":1e-4}],
    "M07_CNNLSTMEF":[
        {"cnn_channels":96,"kernel_size":3,"hidden_size":128,"num_layers":2,"dropout":0.20,"lr":9e-4,"weight_decay":1e-4},
        {"cnn_channels":128,"kernel_size":3,"hidden_size":192,"num_layers":2,"dropout":0.25,"lr":7e-4,"weight_decay":1e-4}],
    "M08_CNNTransformerLF":[
        {"cnn_channels":128,"kernel_size":3,"d_model":128,"nhead":4,"num_layers":2,"dim_ff":256,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.15,"lr":8e-4,"weight_decay":1e-4},
        {"cnn_channels":192,"kernel_size":3,"d_model":192,"nhead":6,"num_layers":2,"dim_ff":384,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.20,"lr":6e-4,"weight_decay":1e-4}],
    "M09_CNNLSTMLF":[
        {"cnn_channels":96,"kernel_size":3,"hidden_size":128,"num_layers":2,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.20,"lr":9e-4,"weight_decay":1e-4},
        {"cnn_channels":128,"kernel_size":3,"hidden_size":192,"num_layers":2,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.25,"lr":7e-4,"weight_decay":1e-4}],
    "M10_LSTMTransformerLF":[
        {"lstm_hidden":128,"lstm_layers":1,"d_model":128,"nhead":4,"transformer_layers":2,"dim_ff":256,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.15,"lr":7e-4,"weight_decay":1e-4},
        {"lstm_hidden":192,"lstm_layers":1,"d_model":192,"nhead":6,"transformer_layers":2,"dim_ff":384,"static_hidden":64,"static_emb":32,"fusion_hidden":128,"dropout":0.20,"lr":5e-4,"weight_decay":1e-4}]
}


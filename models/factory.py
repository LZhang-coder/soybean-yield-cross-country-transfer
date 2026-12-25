# -*- coding: utf-8 -*-

def build_dl_model(model_id,p):
    if model_id=="M03_CNN":
        from .cnn1d import CNN1DRegressor; return CNN1DRegressor(p)
    if model_id=="M04_LSTM":
        from .lstm import LSTMRegressor; return LSTMRegressor(p)
    if model_id=="M05_Transformer":
        from .transformer import TransformerRegressor; return TransformerRegressor(p)
    if model_id=="M06_CNNTransformerEF":
        from .cnn_transformer_ef import CNNTransformerEFRegressor; return CNNTransformerEFRegressor(p)
    if model_id=="M07_CNNLSTMEF":
        from .cnn_lstm_ef import CNNLSTMEFRegressor; return CNNLSTMEFRegressor(p)
    if model_id=="M08_CNNTransformerLF":
        from .cnn_transformer_lf import CNNTransformerLFRegressor; return CNNTransformerLFRegressor(p)
    if model_id=="M09_CNNLSTMLF":
        from .cnn_lstm_lf import CNNLSTMLFRegressor; return CNNLSTMLFRegressor(p)
    if model_id=="M10_LSTMTransformerLF":
        from .lstm_transformer_lf import LSTMTransformerLFRegressor; return LSTMTransformerLFRegressor(p)
    raise ValueError(model_id)


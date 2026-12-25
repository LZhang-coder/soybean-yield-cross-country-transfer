# Data access

YieldSAT is the source of soybean yield, Sentinel-2 and weather observations: https://yieldsat.github.io/ . Obtain data under the terms provided by YieldSAT. Soil and topographic inputs used by the source workflow are described in the manuscript and preprocessing code.

This repository does not contain raw data, processed arrays, split indices, model weights or result files. Before running the model workflow, arrange the prepared files at the repository-relative paths documented in `configs/training_config.py` (`03_processed/` and `04_splits/`). The expected model inputs are `sample_index.parquet`, `y.npy`, `X_temporal.npy` with shape `[N,20,24]`, `X_static.npy` with shape `[N,20]`, and `X_tabular.npy` with shape `[N,500]`. The three split index files identify Argentine development, Argentine independent holdout and Brazilian external test samples.


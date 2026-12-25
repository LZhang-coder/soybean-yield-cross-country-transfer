# Cross-country transferability of soybean yield prediction

Research code accompanying **“Cross-country transferability of high-resolution soybean yield prediction and shifts in multimodal information reliance.”** The project evaluates high-resolution soybean yield prediction trained and validated in Argentina and transferred without target-domain fitting to Brazil.

The repository contains the model-input assembly used by the learning code, the farm-disjoint split utility, nine paper models, the Bayesian search and final training/evaluation routines. It excludes raw YieldSAT data, processed arrays, checkpoints and archived results. No DOI, public repository URL or license is stated here because these have not been assigned.

## Study design and models

Inputs are 20 relative growing-season nodes with 24 dynamic predictors and 20 static predictors. XGBoost uses the flattened 500-feature representation. Deep models consume the temporal and static inputs separately, except early-fusion models, which combine static and dynamic variables at every time node. The nine manuscript models map to the original run identifiers as follows:

| Paper ID | Model | Source run ID |
|---|---|---|
| M1 | XGBoost | M02_XGB |
| M2 | 1D-CNN | M03_CNN |
| M3 | LSTM | M04_LSTM |
| M4 | Transformer | M05_Transformer |
| M5 | CNN-Transformer-EF | M06_CNNTransformerEF |
| M6 | CNN-LSTM-EF | M07_CNNLSTMEF |
| M7 | CNN-Transformer-LF | M08_CNNTransformerLF |
| M8 | CNN-LSTM-LF | M09_CNNLSTMLF |
| M9 | LSTM-Transformer-LF | M10_LSTMTransformerLF |

The retained final workflow uses farm-disjoint Argentina development training and validation subsets. Optuna TPE maximizes validation pixel R²; neural networks use AdamW and MSE with validation-MSE early stopping and checkpoint retention. Brazil is external testing only. See `configs/training_config.py` and the source comments for run settings. The source audit records 30 target trials for XGBoost and 25 per deep model, sampler seed 212, training seed 42, batch size 4,096, maximum 250 epochs and patience 10 in final training.

## Repository layout

- `models/`: the nine model implementations and factory.
- `utils/`: scaling, training, metrics, I/O, search spaces and configuration loader.
- `configs/training_config.py`: paths, dimensions, seeds and model settings.
- `build_*_input.py`, `validate_inputs.py`: compact assembly/validation of model arrays from prepared modality arrays.
- `prepare_splits.py`: Argentina/Brazil and farm-disjoint split index generation.
- `optimize.py`, `train.py`, `evaluate.py`: Bayesian optimization, final model training and independent evaluation.
- `data/README.md`: data access and expected local files.

## Data and environment

YieldSAT access information is available at [https://yieldsat.github.io/](https://yieldsat.github.io/). Obtain the data directly from its official source and follow its access terms. This repository does not redistribute it. Place prepared inputs in the local `03_processed/` and `04_splits/` locations listed in `configs/training_config.py`; see `data/README.md` for required array shapes. Set `SOYBEAN_PROJECT_ROOT` if the prepared data and result folders are rooted elsewhere.

Create an environment with Python 3.9 or later (the source project used multiple Python versions; exact versions were not recorded in a lock file):

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The listed packages are direct imports in the retained workflow, not a claim of a fully locked environment. CUDA availability and compatible PyTorch/XGBoost builds depend on the local machine.

## Workflow

Run commands from the repository root. The scripts expect the prepared source arrays described above.

```bash
# Assemble combined dynamic, static and tabular arrays where component arrays exist
python build_dynamic_input.py
python build_static_input.py
python build_tabular_input.py
python validate_inputs.py

# Build transfer split indices when starting from the complete sample index
python prepare_splits.py

# Tune the nine paper models; this is compute-intensive and is not needed to use archived checkpoints
python optimize.py

# Train final models using selected hyperparameters
python train.py

# Evaluate Argentine independent holdout and Brazilian external set
python evaluate.py
```

The model scripts save outputs beneath `05_model_results/MAIN_FARM_BAYES_ARG_DEV/` and split files beneath `04_splits/`. The Brazilian index must remain excluded from tuning and training. Do not run optimization or training if the goal is only to inspect the code.

Evaluation reports pixel and field scales with R², RMSE, MAE and NRMSE. NRMSE follows the configured `mean_observed` convention (RMSE divided by mean observed yield, multiplied by 100). Field-scale metrics are calculated after aggregating predictions and observations by field in the evaluation code.

## Reproducibility status

The code was curated from the final farm-Bayesian workflow and model package in the source project. Code syntax and static import/path checks are reported in `docs/code_audit_report.md`. Full data-dependent execution, CUDA checks, model training, Bayesian optimization and metric regeneration were not run for this curation. Therefore, full reproduction has not been validated in this repository.

## Citation and use

When using this code, cite the associated manuscript once its publication metadata is available and cite YieldSAT as instructed by its maintainers. Authors should select and add a license before public release. Until then, reuse terms are not specified by this repository.


# 大豆产量预测跨国迁移研究代码

本项目配套论文 **“Cross-country transferability of high-resolution soybean yield prediction and shifts in multimodal information reliance”**，研究以阿根廷为源域训练和验证，并将模型不经目标域拟合地迁移至巴西测试。

仓库仅包含模型所需的输入阵列拼装、农场分组划分、九种论文模型、贝叶斯优化、最终训练和独立测试代码。不包含 YieldSAT 原始数据、处理后大数组、模型权重和归档结果。论文 DOI、GitHub 地址和许可证尚未确定，因此此处不虚构这些信息。

## 研究设计与模型

输入为20个相对生育季时间节点、24项动态特征和20项静态特征。XGBoost使用展平后的500维特征。深度模型分别接收动态与静态输入；早期融合模型在各时间节点拼接静态和动态特征。论文模型编号与原始代码编号对应如下：

| 论文编号 | 模型 | 原运行编号 |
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

最终流程在阿根廷数据内按农场划分训练与验证集。Optuna TPE以验证像元R²为优化目标；神经网络采用AdamW、MSE损失，并根据验证MSE早停、保存最佳检查点。巴西仅用于外部测试。设置见 `configs/training_config.py` 与源码注释。原项目审计记录的目标试验次数为XGBoost 30次、每个深度模型25次；采样器种子212、训练种子42、最终训练批次4096、最多250轮、耐心值10。

## 目录说明

- `models/`：九种模型实现和模型工厂。
- `utils/`：缩放、训练、指标、I/O、搜索空间和配置加载。
- `configs/training_config.py`：路径、输入维度、随机种子和模型设置。
- `build_*_input.py`、`validate_inputs.py`：由已准备好的模态阵列构建并检查模型输入。
- `prepare_splits.py`：阿根廷/巴西及农场分组划分索引。
- `optimize.py`、`train.py`、`evaluate.py`：贝叶斯优化、最终训练和独立测试。
- `data/README.md`：数据来源和本地文件要求。

## 数据与环境

YieldSAT官方地址：[https://yieldsat.github.io/](https://yieldsat.github.io/)。请从官方来源获取数据并遵守其数据获取条款，本仓库不再分发数据。将准备好的输入放置于 `configs/training_config.py` 所指的本地 `03_processed/` 和 `04_splits/` 目录。所需数组及形状见 `data/README.md`。如数据位于其他根目录，可设置环境变量 `SOYBEAN_PROJECT_ROOT`。

建议使用 Python 3.9 或更新版本（原始项目使用过多个Python版本，没有提供锁定文件）：

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

依赖文件列出保留代码的直接依赖，不代表已锁定完整环境。CUDA及PyTorch/XGBoost构建需与本机环境匹配。

## 运行流程

在仓库根目录执行。脚本要求本地已有对应的处理后输入：

```bash
python build_dynamic_input.py
python build_static_input.py
python build_tabular_input.py
python validate_inputs.py

# 从完整样本索引生成迁移划分索引（如尚未生成）
python prepare_splits.py

# 九种模型的贝叶斯搜索，计算量较大
python optimize.py

# 使用选定超参数训练最终模型
python train.py

# 测试阿根廷独立留出集与巴西外部集
python evaluate.py
```

模型输出写入 `05_model_results/MAIN_FARM_BAYES_ARG_DEV/`，划分文件写入 `04_splits/`。巴西数据必须保持在调参和训练之外。如仅需查看代码，不要执行耗时的优化或训练。

评价在像元和田块尺度计算R²、RMSE、MAE和NRMSE。NRMSE按配置中的 `mean_observed` 定义，即RMSE除以观测产量均值再乘100。田块尺度指标由评价代码按田块聚合观测值和预测值后计算。

## 复现状态

代码整理自原项目最终农场贝叶斯优化流程及模型包。语法和静态导入/路径检查记录在 `docs/code_audit_report.md`。本次未运行依赖完整性验证、真实数据流程、CUDA检查、模型训练、贝叶斯优化或指标再计算，因此不能宣称已完整复现。

## 引用与使用

使用代码时，请在论文出版信息确定后引用该论文，并按YieldSAT维护者说明引用数据。公开前请由作者选择并添加许可证；当前仓库未声明代码复用许可。


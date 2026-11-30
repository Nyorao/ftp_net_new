# FTP-Net 脊柱 MRI 半监督分割

## 项目概览

该项目面向 2D 脊柱 MRI 的 20 类语义分割（背景 + 19 个解剖类别），将图像的频率信息和临床文本提示引入双分支 Cross Pseudo Supervision（CPS）训练。

- 左分支：Swin-UMamba 文本交互网络，输入原图与低频图，并融合固定解剖描述和样本级文本。
- 右分支：ConvNeXt 像素分支，输入原图与高频图，并使用预生成的类别文本嵌入。
- 有标签数据：两个分支都使用 `0.4 * CrossEntropy + 0.6 * Dice`。
- 无标签数据：两个分支互相生成伪标签；当前版本让左分支重点学习右分支的边界，让右分支重点学习左分支的内部区域。
- 长尾处理：类别 9/19 的样本以 3 倍权重过采样，并有 50% 概率执行以稀有类别为中心的 ROI crop；稀有样本还使用更强的数据增强。

主要入口：

- `train.py`：加载 YAML、初始化模型并启动训练。
- `trainer.py`：半监督采样、损失、优化、周期评估和最优权重保存。
- `test.py`：测试切片推理、PNG 重建 MHA、计算 Dice/HD95/Jaccard/ASD。
- `test_new.py`：验证集推理，并生成“原图 / GT / 预测”对比图。
- `config.py`：YAML 配置读取工具。
- `preprocess/`：切片、频率视图和文本的预处理脚本。
- `evaluation3d/`：切片重建与独立 3D 评估，见 [评估说明](evaluation3d/README.md)。
- `benchmarks/recent_ssl/`：第三方基线适配，见 [基线说明](benchmarks/recent_ssl/README.md)。
- `try.py`：仅用于试验文件名拆分，与训练流程无关。

## 数据目录

`root_path` 应指向以下目录结构；同一样本在四个图像目录中必须使用相同文件名，文本使用相同 stem 的 `.txt` 文件：

```text
DATA_ROOT/
├── train/
│   ├── image/
│   ├── low_frequency/
│   ├── high_frequency/
│   ├── label/
│   └── text/
├── valid/
│   └── image, low_frequency, high_frequency, label, text/
└── test/
    └── image, low_frequency, high_frequency, label, text/
```

图像和标签由 MONAI 的 `PILReader` 读取，因此应为 PIL 可读的 2D 文件；标签像素值应为 `0..19`。样本级文本缺失时会自动使用 `Clinical description missing.`。

训练集按文件名排序后，前 `labelnum` 个样本被视为有标签数据，`labelnum:max_samples` 被视为无标签数据。准备数据时必须保证这个排序约定正确，同时满足：

```text
0 < labeled_bs < batch_size
labelnum >= labeled_bs
max_samples - labelnum >= batch_size - labeled_bs
max_samples <= train/image 中的样本数
```

## Quick Start

### 1. 创建环境

项目没有锁定依赖版本。建议使用 Python 3.10，并先按照本机 CUDA/驱动安装匹配的 PyTorch，再安装其余依赖：

```bash
conda create -n ftpnet python=3.10 -y
conda activate ftpnet

# 按 https://pytorch.org/ 的命令安装与机器 CUDA 匹配的 torch/torchvision
pip install monai transformers timm mamba-ssm dynamic-network-architectures \
  segmentation-models-pytorch SimpleITK medpy opencv-python pillow matplotlib \
  tensorboardX scipy PyWavelets einops nibabel pyyaml tqdm
```

`mamba-ssm` 对 PyTorch、CUDA 和编译器版本较敏感；应在 PyTorch 安装成功后再安装。当前代码大量直接调用 `.cuda()`，必须在可用的 NVIDIA CUDA 环境中运行，CPU-only 环境不能直接执行。

### 2. 检查预训练资源

数据、预训练权重和实验输出保存在本地。从项目根目录准备以下资源：

| 资源 | 本地路径 |
|---|---|
| [CXR-BERT-general](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-general) | `pretrained_model/BiomedVLP-CXR-BERT-general/` |
| [ConvNeXt-Tiny](https://huggingface.co/facebook/convnext-tiny-224) | `pretrained_model/convnext-tiny-224/` |
| [VMamba-Tiny 第 292 轮权重](https://github.com/MzeroMiko/VMamba/releases/tag/%23v0cls) | 将 `vssmtiny_dp01_ckpt_epoch_292.pth` 保存为 `pretrained_model/vssmtiny_epoch_292.pth` |

准备好 CXR-BERT 后，运行以下命令生成 `class_embedding/spider_txt_encoding_BiomedVLP-CXR-BERT-general.pth`：

```bash
python -m class_embedding.bert_embedding_spider
```

### 3. 修改配置

编辑 `configs/ftp_net.yaml`，至少确认：

```yaml
root_path: /absolute/path/to/DATA_ROOT
output_dir: ./save_models/my_experiment
labelnum: 1492
max_samples: 3732
batch_size: 12
labeled_bs: 6
```

当前默认实验为 200 epoch、输入尺寸 224、AdamW 学习率 `1e-4`、随机种子 42。每个 batch 含 6 个有标签和 6 个无标签样本。

注意：`max_iterations`、`num_workers`、`cache-mode` 和 `amp-opt-level` 虽然出现在 YAML 中，但当前训练代码没有实际使用它们。实际总迭代数为 `max_epochs * len(trainloader)`，训练 DataLoader 的 worker 数硬编码为 4。

### 4. 启动训练

从项目根目录运行，按机器配置选择可用的 GPU。

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/ftp_net.yaml
```

后台运行示例：

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --config configs/ftp_net.yaml > train_my_experiment.log 2>&1 &
```

训练输出：

```text
OUTPUT_DIR/
├── log.txt
├── log/                    # TensorBoard events
├── test/                   # 周期评估的预测 PNG
└── ftp_net_best_model.pth  # 按平均 Dice 保存的最优权重
```

从第 60 个 epoch（日志中的 epoch 59）开始，每 10 个 epoch 评估一次。可用以下命令查看训练曲线：

```bash
tensorboard --logdir OUTPUT_DIR/log
```

### 5. 验证和测试

配置中的 `output_dir` 必须指向包含 `ftp_net_best_model.pth` 的目录。

```bash
# 验证集指标 + 最多 10 张三联可视化
python test_new.py --config configs/ftp_net.yaml --max_visual 10

# 测试集推理 + 2D PNG 重建 3D MHA + 额外指标
python test.py --config configs/ftp_net.yaml
```

`test.py` 的 3D 标签目录默认取 `root_path` 的上级目录下的 `mha/test/label`。其他目录可在 YAML 中通过 `mha_label_path` 指定。

Qwen 文本生成脚本使用环境变量 `DASHSCOPE_API_KEY`，批处理入口也支持从本地 `.env` 读取。生成文本前需要安装对应客户端（Flash 使用 `dashscope`，Max 使用 `openai` 和 `httpx`）。

## 历史日志摘要

下表的“最佳”按日志中最高平均 Dice 选取；不同数据根目录、划分和空间信息会影响 HD95，因此跨数据集时不宜直接横向比较。

| 日志 | 有标签/总样本 | 最佳 Dice | 同次 HD95 | Epoch | 状态 |
|---|---:|---:|---:|---:|---|
| `spineseg_train_v7.log` | 800/1729 | 0.680546 | 23.760759 | 119 | 完成 200 epoch，使用另一数据根目录 |
| `train_v5.log` | 5000/10243 | 0.654326 | 7.436843 | 109 | 停在 epoch 约 140 |
| `train_v6.log` | 2500/5000 | 0.652059 | 8.720068 | 109 | 完成 200 epoch |
| `train_v7.log` | 3400/6859 | **0.682787** | **7.298870** | 159 | 完成 200 epoch；同类历史实验中最佳 Dice |
| `train_v8.log` | 746/3732（20%） | 0.621954 | 12.662549 | 159 | 完成 200 epoch；日志中曾出现一次 CUDA OOM |
| `train_v8_40%.log` | 1492/3732（40%） | 0.662431 | 9.533793 | 169 | 完成 200 epoch |
| `train_try_classaugment+oversampleingx3.log` | 1492/3732 | — | — | — | 停在 iteration 10773，尚未进入首次评估 |
| `train_try_classaugment+oversampleingx3+ROIcorp.log` | 1492/3732 | — | — | — | 停在 iteration 10638，尚未进入首次评估 |

两个 `train_try_*` 历史实验每轮包含 248 个迭代，均在约第 43 轮停止。

历史完成日志中类别 19 的 Dice 一直为 0、HD95 为 NaN，说明该类别可能极少、标签映射可能有误，或模型始终没有预测出该类；这是比总体 Dice 更值得优先排查的问题。

## 已知问题

1. `trainer.py` 的周期评估默认使用 `test`。需要独立验证集选模时，在 YAML 中设置 `eval_split: valid`，并准备 `valid/` 数据。
2. 训练和推理均需要 CUDA。训练入口接受环境变量 `CUDA_VISIBLE_DEVICES`，两个推理脚本在入口内设置为 `0`。
3. 推理调用文本/低频左分支，日志记录的是该分支的评估指标。
4. YAML 中的数据路径及部分辅助脚本中的路径来自原实验机器，运行前请按本地目录调整。项目尚未锁定依赖版本。


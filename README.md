# FTP-Net：频率与文本提示引导的半监督脊柱 MRI 分割

FTP-Net 面向 2D 矢状位脊柱 MRI 的 20 类语义分割（背景 + 19 个解剖结构），在双分支 Cross Pseudo Supervision（CPS）半监督框架中同时引入**图像频率分解**和**文本提示**。

> 论文信息待补充。若使用本代码，请在论文发表后引用对应文章（见 [引用](#引用)）。

## 目录

- [方法概览](#方法概览)
- [仓库结构](#仓库结构)
- [环境安装](#环境安装)
- [预训练资源](#预训练资源)
- [数据准备](#数据准备)
- [训练](#训练)
- [评估](#评估)
- [精度优化选项](#精度优化选项)
- [配置说明](#配置说明)
- [单元测试](#单元测试)
- [已知限制](#已知限制)
- [引用](#引用)
- [致谢](#致谢)

## 方法概览

| 组成 | 输入 | 结构 | 文本信息 |
|---|---|---|---|
| 左分支 `branch1` | 原图 + 低频图（DWT LL） | Swin-UMamba（VMamba-Tiny 编码器） | 固定解剖描述 + 样本级文本，经 CXR-BERT 编码后由 APGM 与最深层特征融合 |
| 右分支 `branch2` | 原图 + 高频图 | ConvNeXt-Tiny 编码器 + U 形解码器 | 20 个类别名称的 CXR-BERT 嵌入，经 PSGM 与最深层特征融合 |

每个分支输出两个预测：纯视觉输出和文本融合输出。推理和评估只使用**左分支的文本融合输出**。

训练损失（`trainer.py`）：

1. **有监督损失**：两个分支的文本融合输出均使用 `0.4 * CE + 0.6 * Dice`。
2. **CPS 损失**（整个 batch）：两个分支互相生成 argmax 伪标签。左分支的 CE 只在右分支伪标签的**边界**区域计算，右分支的 CE 只在左分支伪标签的**内部**区域计算（形态学膨胀/腐蚀，核大小 5）；Dice 项在全图计算。
3. **分支内自监督**（仅无标签样本）：每个分支用文本融合输出的伪标签监督自己的纯视觉输出。
4. 总损失 `a * L_sup + L_cps + b * L_self`，其中 `a = max(1, 1.25 - 0.005·epoch)`，`b = min(0.25, 0.005·epoch)`。

长尾处理：类别 9（椎体 T9）和 19（椎间盘 T9/T10）为稀有类别。

- 含稀有类别的**有标签**样本在采样时以 3 倍权重过采样（`rare_oversample_weight`，默认 3.0）。
- 含稀有类别的训练样本使用更强的空间增强；配置了 `augmentation` 的实验改用 `dataset/rare_augmentation.py` 中的“保留稀有类别”的增强，并可选上下文裁剪和样本文本 dropout（见 [配置说明](#配置说明)）。

## 仓库结构

```text
.
├── train.py                  # 训练入口
├── trainer.py                # 半监督训练循环、周期评估、选模
├── test.py                   # 测试集推理 → PNG → 重建 3D（MHA/NIfTI）→ Dice/HD95/Jaccard/ASD
├── test_new.py               # 验证集推理 + “原图 / GT / 预测”对比图
├── config.py                 # YAML 配置读取与命令行覆盖
├── configs/                  # 实验配置
├── model/                    # CPS 双分支网络（Swin-UMamba 文本分支、ConvNeXt 像素分支、融合模块）
├── dataset/                  # 数据集、双流采样器、稀有类别增强
├── utils/                    # 损失、切片推理、3D 重建与评估（png2mha_evaluate_order.py）、区域诊断、启动工具
├── class_embedding/          # 类别文本嵌入生成脚本
├── preprocess/               # 切片、频率分解、文本生成等预处理脚本
├── evaluation3d/             # 更严格的独立 3D 评估器（物理 spacing），见其 README
├── benchmarks/recent_ssl/    # 对比方法在 SPIDER 上的适配，见其 README
├── scripts/                  # 实验启动与审计脚本
├── losses/                   # 备用分割损失集合（主流程未使用）
└── docs/experiment_log.md    # 历史实验日志摘要
```

## 环境安装

代码直接调用 `.cuda()`，**必须在 NVIDIA GPU + CUDA 环境中运行**。原实验使用 Python 3.10。

```bash
conda create -n ftpnet python=3.10 -y
conda activate ftpnet

# 1. 按 https://pytorch.org/get-started/locally/ 安装与本机 CUDA 匹配的 torch / torchvision
# 2. 安装其余依赖（mamba-ssm 需在 torch 之后安装，对 CUDA/编译器版本敏感）
pip install -r requirements.txt
```

`requirements.txt` 目前**没有锁定版本**。复现论文结果前，建议在原实验环境中执行 `pip freeze > requirements-lock.txt` 并随代码发布。

## 预训练资源

以下资源不随仓库分发，请放到项目根目录下的对应位置：

| 资源 | 本地路径 |
|---|---|
| [CXR-BERT-general](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-general) | `pretrained_model/BiomedVLP-CXR-BERT-general/` |
| [ConvNeXt-Tiny](https://huggingface.co/facebook/convnext-tiny-224) | `pretrained_model/convnext-tiny-224/` |
| [VMamba-Tiny 第 292 轮权重](https://github.com/MzeroMiko/VMamba/releases/tag/%23v0cls) | 将 `vssmtiny_dp01_ckpt_epoch_292.pth` 保存为 `pretrained_model/vssmtiny_epoch_292.pth` |

然后生成右分支使用的类别文本嵌入（输出 `class_embedding/spider_txt_encoding_BiomedVLP-CXR-BERT-general.pth`）：

```bash
python -m class_embedding.bert_embedding_spider
```

## 数据准备

### 目录结构

配置中的 `root_path` 指向如下目录。同一切片在 `image / low_frequency / high_frequency / label` 中必须同名；样本级文本为同 stem 的 `.txt` 文件，所在子目录由 `text_subdir` 指定（默认 `text`，Qwen 实验为 `qwen_text`）。

```text
DATA_ROOT/                       # = root_path
├── train/
│   ├── image/                   # 例如 SPIDER_184_11_23.png（<病例>_<切片序号>_<切片总数>.png）
│   ├── low_frequency/
│   ├── high_frequency/
│   ├── label/                   # 像素值 0..19
│   └── text/  (或 qwen_text/)   # SPIDER_184_11_23.txt
├── valid/                       # 同上
└── test/                        # 同上
```

### 3D 标签（用于 3D 评估）

训练中的周期评估、`test.py` 和 `test_new.py` 默认把 2D 预测切片重组为 3D 体数据后再计算指标，因此每个评估划分都需要对应的 3D 标签。默认在 `root_path` 的**上级目录**中依次查找 `mha/` 和 `nii/`：

```text
<root_path 的上级目录>/
├── mha/                         # SPIDER：<病例>.mha，对应切片 <病例>_<i>_<n>.png
│   ├── valid/label/
│   └── test/label/
└── nii/                         # MRSpineSeg：mask_caseXXX.nii.gz，对应切片 CaseXXX_<i>_<n>.png
    ├── valid/label/
    └── test/label/
```

也可以在 YAML 中用 `volume_root`（其下为 `<split>/label/`）或 `valid_volume_label_dir` / `test_volume_label_dir` 直接指定目录；旧键 `mha_label_path` 仍作为测试集目录使用。支持 `.mha`、`.mhd`、`.nrrd`、`.nii`、`.nii.gz`，重组结果按参考体数据的格式和几何信息（spacing / origin / direction）保存。

要求：

- 每个评估划分必须包含**完整的病例**（某病例的全部切片都在同一划分中），切片名为 `<病例>_<切片序号>_<切片总数>.png`。病例名与 3D 文件名按忽略大小写、忽略 `mask_` 前缀匹配。
- 3D 标签的类别值应与 PNG 标签一致（0..19）；若是 SPIDER 原始值（椎管 100、椎间盘 201–209），会自动按预处理的映射转换。
- 切片方向不再依赖数据集特定的规则：每个病例的方向和切片顺序由 `DATA_ROOT/<split>/label` 中的 GT 切片与 3D 标签**逐体素精确匹配**得到，匹配失败会直接报错。
- 训练开始前会先检查上述条件，避免训练到一半才在评估时失败。没有 3D 标签时，设置 `eval_3d: false` 退回逐切片 2D 指标。

### 约定与检查

- 图像和标签由 MONAI `PILReader` 读取，必须是 PIL 可读的 2D 图像。
- 训练集按文件名排序后，前 `labelnum` 个视为有标签，`[labelnum, max_samples)` 视为无标签。划分必须满足这个排序约定，并且：

  ```text
  0 < labeled_bs < batch_size
  labelnum >= labeled_bs
  max_samples - labelnum >= batch_size - labeled_bs
  max_samples <= train/image 中的切片数
  ```

- 默认（`strict_text` 未设置且 `text_subdir: text`）时缺失的文本会被替换为 `Clinical description missing.`；`text_subdir` 不是 `text` 时默认严格检查，缺文本直接报错。
- 标签映射（SPIDER 原始值 → 训练值）：椎体 1–9 不变（L5…T9），椎管 100 → 10，椎间盘 201–209 → 11–19（L5/S…T9/T10）。

### 预处理脚本（参考流程）

`preprocess/` 下的脚本把路径写在文件顶部常量中，运行前需按本地目录修改：

| 步骤 | 脚本 |
|---|---|
| 3D MHA → 2D PNG 切片与标签映射 | `preprocess/mha2png.py`（SpineSeg 用 `preprocess/nii2png.py`） |
| 按稀有类别分层划分 train/valid/test | `preprocess/split_dataset_by_minclass2.py` |
| Haar DWT 低频 / 高频图 | `preprocess/gen_frequency.py` |
| 样本级文本（基于标签模板） | `preprocess/gen_text2.py` |
| 样本级文本（Qwen 多模态模型） | `preprocess/qwen3_8_flash_batch.py`，需环境变量 `DASHSCOPE_API_KEY`（也可放在本地 `.env`） |

## 训练

所有命令都在项目根目录执行，GPU 用 `CUDA_VISIBLE_DEVICES` 选择。

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/ftp_net.yaml
```

不修改 YAML 也可以用 `--opts` 覆盖**已有的顶层键**（嵌套的 `augmentation.*` 不支持）：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/ftp_net.yaml \
  --opts root_path /path/to/DATA_ROOT output_dir ./save_models/exp1
```

后台运行：

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --config configs/ftp_net.yaml > train_exp1.log 2>&1 &
```

`scripts/run_*.sh` 会额外保存配置副本和源码快照，并拒绝覆盖已有的实验目录。如需在脚本中激活 conda，设置 `CONDA_ACTIVATE=/path/to/anaconda3/bin/activate CONDA_ENV=<环境路径>`。

输出目录：

```text
OUTPUT_DIR/
├── log.txt                     # 训练日志
├── log/                        # TensorBoard（tensorboard --logdir OUTPUT_DIR/log）
├── valid/ 或 test/             # 周期评估 / 训练后测试的预测 PNG
│   └── volumes/                # 重组的 3D 预测（.mha / .nii.gz）与 metrics_3d.json
├── ftp_net_best_model.pth      # 周期评估平均 Dice 最高的权重（3D 模式下按 3D mean Dice 选择）
├── ftp_net_final_model.pth     # 仅 final_test_only / test_after_training
├── final_test_metrics.json     # 仅 final_test_only / test_after_training
└── class_metrics.jsonl         # 仅 track_class_metrics: true
```

默认从第 `max_epochs / 4` 个 epoch 起每 `eval_interval` 个 epoch 评估一次（200 epoch 时为第 60、70、…、200 个 epoch），起点可用 `eval_start_epoch` 修改。

## 评估

`output_dir` 必须指向包含 checkpoint 的实验目录。

```bash
# 测试集：2D 推理 → 保存 PNG → 重组 3D（MHA / NIfTI）→ 每类 Dice / HD95 / Jaccard / ASD
CUDA_VISIBLE_DEVICES=0 python test.py --config configs/ftp_net.yaml

# 验证集：2D 指标 + 最多 10 张“原图 / GT / 预测”对比图 + 3D 指标
CUDA_VISIBLE_DEVICES=0 python test_new.py --config configs/ftp_net.yaml --max_visual 10
```

已有预测 PNG 时，可以单独运行 3D 重组和评估（SPIDER 与 MRSpineSeg 用同一个命令）：

```bash
python -m utils.png2mha_evaluate_order \
  --slice-path OUTPUT_DIR/predictions \
  --label-path /path/to/nii/test/label \
  --label-png-path DATA_ROOT/test/label \
  --output-path OUTPUT_DIR/predictions/volumes \
  --spacing voxel               # 默认，旧版体素单位；physical 为 mm
```

| 脚本 | 读取的权重 | 输出 |
|---|---|---|
| `test.py` | `ftp_net_best_model.pth`（`final_test_only: true` 时为 `ftp_net_final_model.pth`） | `OUTPUT_DIR/predictions/`、`predictions/volumes/`、`OUTPUT_DIR/test_log/` |
| `test_new.py` | `ftp_net_best_model.pth` | `OUTPUT_DIR/val_predictions/`、`val_predictions/volumes/`、`val_visualizations/`、`val_log/` |

3D 指标约定（与旧评估脚本一致，便于和历史结果对照）：背景不计；某病例中 GT 不含某类时该病例-类别对不计（即使有假阳性）；GT 有而预测为空时 Dice = Jaccard = 0、HD95/ASD 不计；每类结果为跨病例平均，`mean Dice` 为各病例类别均值再跨病例平均（`metrics_3d.json` 中另给出 `class_macro`：各类别均值的平均）。HD95/ASD 默认为**体素单位**（`eval_spacing: voxel`，与旧版及历史日志一致）；`eval_spacing: physical` 使用参考体数据的物理 spacing（mm）。

`evaluation3d/` 是另一个更严格的独立评估器（假阳性计 0 等不同约定，只支持 MHA）：

```bash
python -m evaluation3d \
  --prediction-dir OUTPUT_DIR/predictions \
  --reference-dir /path/to/mha/test/label \
  --output-dir evaluation_runs/exp1
```

详见 [evaluation3d/README.md](evaluation3d/README.md)。对比方法见 [benchmarks/recent_ssl/README.md](benchmarks/recent_ssl/README.md)。

## 精度优化选项

以下选项默认全部关闭，旧配置的训练行为不变。`configs/ftp_net_opt.yaml` 打开了推荐组合。**目前只在 CPU、合成数据上验证过正确性，尚无真实数据上的精度结果。**

### 1. 不用重训：先在已有权重上试

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/compare_inference.py --config configs/ftp_net_qwen_valid.yaml --split valid
```

每张切片只前向一次，输出原始推理、对齐上采样、双分支集成（0.3 / 0.5）及 3D 小连通域清理的 3D 指标对照表。请在 valid 上选择，不要在 test 上调参。

| 键 | 含义 |
|---|---|
| `eval_upsample` | `legacy`（默认）：在网络分辨率 argmax 后最近邻放大；`logits`：概率按训练标签的像素网格双线性上采样后再 argmax |
| `label_grid` | 权重训练时的标签缩放网格，旧权重必须是 `legacy`（默认） |
| `eval_ensemble` | 右分支文本引导输出的权重，默认 0 |
| `eval_postprocess` / `eval_postprocess_min_fraction` | 3D 去除小于该类最大连通域 2% 的碎片，只使用预测；默认关闭 |

原流程的问题：训练标签用 `nearest` 缩放（取 `floor(j*s)`），图像用像素中心对齐的 bicubic，推理时又用角点对齐的 `zoom`，三者网格不一致。在约 640 像素的合成切片上，假设网络完美拟合训练标签，原流程的 3D Dice 上限为 0.915（椎间盘 0.863），改用 `logits` 后为 0.965（椎间盘 0.944）。这是上限，不是预期提升。

### 2. 重新训练

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_opt_ablation.sh s0_baseline
CUDA_VISIBLE_DEVICES=0 bash scripts/run_opt_ablation.sh sup_only
CUDA_VISIBLE_DEVICES=0 bash scripts/run_opt_ablation.sh s1_teacher   # 后续 s2_data s3_model s4_res320
```

`sup_only` 是必须跑的对照：设置与 s1 相同，但不使用任何无标签损失。

在合成数据上用小型 U-Net 替身跑过一次（真实 `trainer.py` 和数据流程，600 次迭代，每组 2 个种子的 3D 测试 Dice）：

| 设置 | Dice | 椎间盘 Dice | 从未预测出的椎间盘类别数（共 9 类） |
|---|---|---|---|
| 旧训练策略 | 0.598 / 0.593 | 0.295 / 0.279 | 4 / 5 |
| 旧策略 + v2 增强 | 0.331 / 0.390 | 0 / 0 | 9 / 9 |
| 仅有监督（无标签损失权重不超过 0.7%） | 0.792 / 0.728 | 0.683 / 0.571 | 0 / 1 |
| `mean_teacher` | 0.721 / 0.769 | 0.627 / 0.663 | 0 / 0 |
| `mean_teacher` + v2 增强 + `label_grid: exact` + `logits` | 0.812 / 0.742 | 0.756 / 0.625 | 0 / 0 |

旧 CPS 损失在这里压制了细小类别，结果低于仅有监督；新策略修复了这一点，但**没有显示出超过仅有监督的增益**。训练很短且不是真实网络，这些数字只用来决定实验顺序，不能写进论文。

步骤是累加的，各步都用 `eval_upsample: logits` 评估，避免把推理修正算作训练收益。请用 `final_test_metrics.json` 中的 `best_valid_dice` 比较，并至少跑 3 个种子（末尾加 `seed 43`）。

| 步骤 | 键 | 作用 |
|---|---|---|
| s1 | `ssl_strategy: mean_teacher` | EMA 教师对原图生成伪标签，学生学习强度扰动后的图；保存和评估 EMA 权重。CPS 只用于无标签样本，保留“边界 / 内部”区域设计 |
| s1 | `ema_decay`、`cps_rampup_epochs`、`pseudo_confidence`、`visual_sup_weight`、`grad_clip` | EMA 系数、无标签损失爬坡、置信度阈值与加权、纯视觉输出的 GT 监督、梯度裁剪 |
| s1 | `freeze_text_eval: true` | 冻结的 CXR-BERT 训练时不再有 dropout（`mean_teacher` 下恒为真） |
| s2 | `label_grid: exact` | 训练标签与图像使用同一像素网格 |
| s2 | `train_aug: v2` | 有效的平移、对比度/偏置场/低分辨率增强；同步重算低高频图；种子可复现；不读取无标签样本的 GT |
| s3 | `text_fusion: masked` | `[PAD]` 不再影响文本融合，并归一化第二路文本特征 |
| s3 | `hires_head: true` | 左分支全分辨率残差细化头（+3.5 万参数，零初始化） |
| s4 | `image_size: 320` + `amp: true` | `image_size` 可为任意 32 的倍数；bfloat16 混合精度（仅 `mean_teacher`） |

### 3. 先检查数据

```bash
python scripts/check_training_data.py --config configs/ftp_net_opt.yaml
python scripts/check_split_overlap.py /data/zhp/dataset_spine_for_next   # 数据根目录或其上级目录
```

第一条检查文件是否齐全，以及每个类别在各划分和**有标签子集**（前 `labelnum` 张）中的切片数和病例数；第二条检查 train / valid / test 之间是否有同一患者。`preprocess/split_dataset_by_minclass2.py` 按**切片**划分，直接使用它的结果会让同一患者出现在多个划分中。

## 配置说明

| 配置 | 用途 | 选模集 | 样本文本 | 稀有类别增强 |
|---|---|---|---|---|
| `ftp_net.yaml` | 默认实验（40% 有标签） | **test** | `text` | 强增强 + 3× 过采样 |
| `ftp_net_opt.yaml` | 精度优化推荐组合（见[精度优化选项](#精度优化选项)） | valid | `qwen_text` | v2 增强 + 3× 过采样 |
| `ftp_net_region_diagnostics.yaml` | 同上，并在 valid 上记录边界/内部区域误差 | test | `text` | 同上 |
| `ftp_net_qwen.yaml` | 固定训练预算，只在最后评估一次测试集 | 不选模（final） | `qwen_text` | 同上 |
| `ftp_net_qwen_valid.yaml` | valid 选模，训练结束后自动评估 test | valid | `qwen_text` | 同上 |
| `ftp_net_qwen_s2.yaml` | 在上一行基础上启用保留稀有类别的增强 | valid | `qwen_text` | `rare_preserve` |
| `ftp_net_qwen_s23.yaml` | s2 + 上下文裁剪（概率 0.3） | valid | `qwen_text` | + `context_crop_probability: 0.3` |
| `ftp_net_qwen_s234.yaml` | s23 + 样本文本 dropout（概率 0.3） | valid | `qwen_text` | + `text2_dropout: 0.3` |

常用键（完整注释见 `configs/ftp_net.yaml`）：

| 键 | 含义 |
|---|---|
| `root_path` / `output_dir` | 数据根目录 / 实验输出目录 |
| `labelnum` / `max_samples` | 有标签切片数 / 训练使用的总切片数 |
| `batch_size` / `labeled_bs` | 每个 batch 的总样本数 / 其中有标签样本数 |
| `eval_split` | 周期评估与选模使用的划分，`test`（默认）或 `valid` |
| `eval_start_epoch` / `eval_interval` | 评估起点与间隔 |
| `final_test_only` | 不做周期评估，训练结束后保存最终权重并评估一次 |
| `test_after_training` | valid 选模结束后加载最优权重评估 test（要求 `eval_split: valid`） |
| `text_subdir` / `strict_text` | 样本文本子目录 / 缺失文本时是否报错 |
| `rare_oversample_weight` | 稀有类别有标签样本的过采样权重，默认 3.0 |
| `track_class_metrics` | 记录每类 Dice、召回和像素计数到 `class_metrics.jsonl` |
| `region_eval_interval` | >0 时每 N 个 epoch 在 valid 上做区域误差诊断 |
| `eval_3d` | 评估时重组 3D 体数据计算指标（默认 `true`）；`false` 为逐切片 2D 指标 |
| `eval_spacing` | 3D HD95/ASD 的单位：`voxel`（默认，与旧版一致）或 `physical`（mm） |
| `eval_orientation` | `auto`（默认，用 GT 切片精确对齐）或 `legacy`（旧版 SPIDER 类别 1/3 规则，仅 MHA） |
| `volume_root` / `valid_volume_label_dir` / `test_volume_label_dir` | 3D 标签位置（见 [3D 标签](#3d-标签用于-3d-评估)） |
| `augmentation` | 稀有类别增强实验的嵌套配置（`rare_preserve`、`min_retention`、`retries`、`context_crop_probability`、`text2_dropout`） |

`max_iterations`、`num_workers`、`z_spacing`、`cache-mode`、`amp-opt-level` 当前**不被代码读取**。实际总迭代数为 `max_epochs × 每轮迭代数`，训练 DataLoader 固定 4 个 worker。

## 单元测试

```bash
pip install pytest
python -m pytest
```

测试覆盖配置解析、稀有类别增强、区域诊断、2D → 3D 重建（含用 `test_slice` 真实写出的预测在 MHA 和 NIfTI 上逐体素往返一致）和对比方法的组件，可以在 CPU 上运行，不需要 `mamba-ssm`。依赖本地数据集或外部基线仓库的测试在资源缺失时自动跳过；可通过 `FTPNET_SPIDER_ROOT`、`FTPNET_SPINESEG_ROOT` 指定数据位置。

## 已知限制

1. **默认配置在测试集上选模**：`ftp_net.yaml`（以及 `eval_split` 未设置的配置）在训练中用 test 划分评估并保存最优权重。报告论文结果时应使用 valid 选模（如 `ftp_net_qwen_valid.yaml`）或固定预算（`final_test_only: true`）。
2. **默认配置的稀有类别增强读取了无标签样本的 GT**：未配置 `augmentation` 时，数据集会扫描全部训练切片（包括无标签部分）的标签来决定哪些样本使用强增强。这在半监督设定下属于标签信息泄漏；`augmentation` 实验（s2/s23/s234）已改为只扫描有标签部分。
3. **基于标签模板的样本文本会泄漏 GT**：`preprocess/gen_text2.py`（和 `gen_frequency.py`）根据每张切片的真实标签写出其中存在的类别，valid / test 也不例外。使用 `text_subdir: text` 且文本由它们生成时，推理输入已包含测试标签信息，结果不能作为正式结果报告；请使用仅由图像生成的文本（`qwen_text`）。
4. **训练增强不可完全复现**：MONAI 随机变换在每次取样时重新构建且没有显式设种子，同一配置、同一种子的两次训练结果会有差异。
5. 训练与推理都要求 CUDA；VMamba 预训练权重路径固定为 `pretrained_model/vssmtiny_epoch_292.pth`。
6. `preprocess/`、`scripts/` 中部分审计脚本仍使用原实验机器上的绝对路径，运行前需按本地目录修改。
7. 依赖版本尚未锁定（见 [环境安装](#环境安装)）。
8. `utils/wave.py` 输出的低/高频图是原图的一半大小，与 `preprocess/gen_frequency.py` 不等价；`train_aug: v2` 需要后者的结果，启动时会检查。

## 引用

论文发表后补充 BibTeX：

```bibtex
@article{ftpnet,
  title   = {TODO},
  author  = {TODO},
  journal = {TODO},
  year    = {TODO}
}
```

## 致谢

本项目使用或参考了 Swin-UMamba、[VMamba](https://github.com/MzeroMiko/VMamba)、[CXR-BERT](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-general)、[ConvNeXt](https://huggingface.co/facebook/convnext-tiny-224) 和 [MONAI](https://github.com/Project-MONAI/MONAI)。数据集为 SPIDER 腰椎 MRI 数据集（发布前请补充数据集与 Swin-UMamba 的官方链接和引用）。

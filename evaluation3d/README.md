# 3D 评估旁路（第一阶段）

这个目录是对 `utils/png2mha_evaluate_order.py` 的旁路重构。现有训练、推理和评估文件均不改动，便于新旧流程对照。

第一阶段解决以下问题：

- 用完整命名规则解析 `<case>_<index>_<count>_pred.png`，避免 `SPIDER_19` 错误匹配 `SPIDER_190`。
- 按数值切片序号排序，而不是字符串排序。
- 重建前一次性检查病例集合、切片数量、缺片、重复片、图像尺寸和标签范围。
- 暂时严格保留旧脚本基于类别 1/3 位置的方向判定，以便与旧流程做可解释对照。
- 将 MHA 的物理 spacing 传给 HD95/ASD；旧脚本输出的是体素距离，不是物理距离。
- 明确记录空类别、假阳性类别和完全漏检类别，不再让 `nanmean` 静默隐藏失败。
- 终端直接输出 class 1–19 各自的 Dice、HD95、Jaccard、ASD 和类别宏平均，不生成逐病例报告。

从项目根目录运行：

```bash
python -m evaluation3d \
  --prediction-dir save_models_spider/test \
  --reference-dir '/path/to/spider/mha/test/label' \
  --output-dir evaluation_runs/save_models_spider
```

输出目录只保留后续评价所需的重建 MHA：

```text
evaluation_runs/save_models_spider/
└── mha/
```

默认拒绝覆盖已有 MHA；确认需要重建时添加 `--overwrite`。若已经完成重建，可添加 `--evaluate-only`。

当前聚合约定：背景类 0 不参与评价；先对每个类别跨病例汇总，再对各类别结果求 Mean。GT 和预测都为空的病例/类别对被排除；假阳性或完全漏检的 Dice/Jaccard 记 0；两者之一为空时 HD95/ASD 显示为 `undefined`，且不进入距离均值。

下一阶段应在项目原训练环境中做两类验证后再替换任何旧入口：

1. 用 GT 切片模拟预测，验证 2D → 3D 回环后体素完全一致。
2. 对同一 checkpoint 同时运行旧、新评估器，逐病例解释方向、空类别策略和物理 spacing 带来的差异。

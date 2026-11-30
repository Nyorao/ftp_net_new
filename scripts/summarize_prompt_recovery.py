"""Build the Chinese audit report and figures from measured artifacts only."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

AUDIT=Path('paper_review/prompt_accuracy_20260924')
OUT=Path('paper_review/rare_recovery_20260924')
ROOT=Path('/data/zhp/dateset_spine copy/spider/slice_png_order')


def read(p):return json.loads(Path(p).read_text())
def pct(x):return '—' if x is None else f'{100*x:.2f}%'
def num(x):return '—' if x is None else f'{x:.4f}'


def main():
    summary=read(AUDIT/'summary.json'); rows=read(AUDIT/'samples.json')
    allm=summary['all']
    text=['# Qwen / GT 提示审计与 class9、class19 修复实验',
        '', '## Material Passport',
        '日期：2026-09-24。来源：本地原始标签、GT/Qwen 文本、已有检查点与本次 GPU 实测；'
        'ARS experiment-agent，run + descriptive validation，版本 v1。'
        '文本统计已全量复核，诊断和校准已实际执行。所有效果为当前固定数据划分上的探索性结果。',
        '', '## 结论',
        'Qwen 的上胸段结构清单很不可靠，但当前检查点几乎不响应 text2 内容变化；'
        '训练病例上的两类分割已经很好，验证病例上却为零。因此证据支持优先处理跨病例编号泛化问题。'
        '继续修改提示词、单独增加训练曝光或短程校准都不足以解决本次失败。'
        '**本次尚未修复两类的测试分类能力。** 顺序编号纠错在验证集有效，'
        '但最终测试 class9 仍为零且产生 6,831 个假阳性像素，class19 Dice 仅 0.1287；'
        '该候选已判定不可采用，原推理流程和权重保持不变。',
        '', '## 1. 文本正确率与主要错误',
        '以原始 PNG 标签中出现的 class1–19 为参照，按结构名称解析文本，归一化椎管的不同句式。'
        '“完全正确”要求结构集合一致；precision/recall 统计结构提及，而非分割像素。'
        '空间方位、病理信息和肉眼可见但未标注结构不在本次正确率定义内。',
        f'所有 {len(rows)} 份 GT 文本的结构集合与标签完全一致（100%）；'
        f'Qwen {allm["invalid_template"]} 份格式违规。GT 主要采用 Observed structures 句式，Qwen 采用 containing 句式；'
        '因此没有把逐字不相同算作识别错误。',
        '', '| 划分 | 切片 | 结构列表完全正确 | 提及精确率 | 提及召回率 | micro-F1 |',
        '|---|---:|---:|---:|---:|---:|']
    for key in ('train_labeled','train_unlabeled','valid','test','all'):
        s=summary[key]
        text.append(f'| {key} | {s["slices"]} | {pct(s["exact_set_accuracy"])} | {pct(s["micro_precision"])} | {pct(s["micro_recall"])} | {num(s["micro_f1"])} |')
    text += ['',f'19 类逐项有/无判断准确率为 {pct(allm["binary_accuracy"])}，但包含大量真阴性，'
        '不适合单独衡量稀有类。全量切片中，仅漏报 '+str(allm['omission_only'])+' 张，仅多报 '+str(allm['extra_only'])+
        ' 张，漏报和多报同时存在 '+str(allm['both'])+' 张。',
        '', '| 类别 | 结构 | GT 阳性切片 | 正确提及 TP | 漏报 FN | 多报 FP | 精确率 | 召回率 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for c,m in allm['classes'].items():
        text.append(f'| {c} | {m["name"]} | {m["tp"]+m["fn"]} | {m["tp"]} | {m["fn"]} | {m["fp"]} | {pct(m["precision"])} | {pct(m["recall"])} |')
    text += ['', '**主要错误项：**',
        '- 胸段越靠上，提及召回率越低：T12 53.33%、T11 27.48%、T10 11.73%、T9 3.53%。椎间盘存在同样梯度。',
        '- 椎管多报 2,886 次，是最大的单项错误；L5/S 椎间盘多报 1,419 次。这里“多报”仅指与标注不一致。',
        '- 最常见的成对漏报是 class6/16（307 张），其次 class6/7/16/17（274 张）。这是截短结构列表的现象，不能仅凭文本确定具体错位一节。',
        '- 稀有类并非只是漏报：Qwen 提及 T9 的 305 次中只有 3 次落在 GT 阳性切片；提及 T9/T10 的 310 次中只有 4 次正确。',
        '', '| 划分 | class9 TP / GT阳性；FP | class19 TP / GT阳性；FP |', '|---|---|---|']
    for key in ('train_labeled','train_unlabeled','valid','test'):
        a,b=(summary[key]['classes'][c] for c in ('9','19'))
        text.append(f'| {key} | {a["tp"]}/{a["tp"]+a["fn"]}；{a["fp"]} | {b["tp"]}/{b["tp"]+b["fn"]}；{b["fp"]} |')
    text += ['', '逐样本原文、漏报/多报列表和原图面积见 `../prompt_accuracy_20260924/samples.json`；'
        '完整类别表见 `class_metrics.csv`，源文件校验值见 `source_sha256.json`。',
        '', '## 2. 固定检查点诊断：提示不是当前唯一瓶颈',
        '使用 s2 的 valid 最优检查点，完整验证集 418 张。网络不更新，只替换 text2。'
        'GT oracle 仅用于离线诊断，未用于训练或最终测试输入。',
        '', '| text2 / 分支 | valid mean Dice | class9 Dice | class19 Dice |', '|---|---:|---:|---:|']
    interventions=read(OUT/'prompt_interventions/results.json')
    interventions['gt_same_template']=read(OUT/'matched_gt_intervention/results.json')['gt_matched']
    for mode,r in interventions.items():
        text.append(f'| {mode} | {r["mean_dice"]:.9f} | {num(r["classes"]["9"]["dice"])} | {num(r["classes"]["19"]["dice"])} |')
    text += ['', '同模板 GT 与 Qwen 的平均 Dice 差仅约 0.000000399。此结果支持当前模型对 text2 内容不敏感，'
        '不等价于证明训练时文本完全无影响。HF 分支能识别少量 class19，但不能同时恢复两类。',
        '代码 `model/fusion.py` 通过 `output = vis2 + gamma * vis3_fused` 引入 text2。各最佳检查点的 gamma 为：']
    text.extend(f'- {k}: {list(v.values())[0]:.9g}' for k,v in read(OUT/'fusion_gates.json').items())
    text += ['gamma 小本身不能代表有效贡献比例，因为残差未统一归一化；提示替换实验提供了行为上的补充证据。']
    tr=read(OUT/'train_rare_diagnostic/results.json')['qwen']
    text += ['', f'52 张有标注稀有类训练切片上，原检查点 class9 Dice={num(tr["classes"]["9"]["dice"])}、'
        f'class19 Dice={num(tr["classes"]["19"]["dice"])}；对应验证两类均为 0。'
        '训练支持分别仅 3 个和 5 个病例，验证均仅 SPIDER_155 一个病例。',
        '', '## 3. 实际执行的新方法',
        '两组监督校准均从相同 s2 最优权重出发，固定原有 1492 张标注切片，每批 6 张：'
        '按病例均衡选 1 张 class9、1 张 class19，另取 4 张普通训练样本，批内不重复。'
        '只用 Qwen 原文及完整视野；冻结编码器和文本融合模块；CE 稀有类权重 5，其他 1，'
        '损失为 0.4 CE + 0.6 原有 Dice。没有无标注 GT 或伪标签损失。',
        '- 分类头校准：只更新最后分割层，lr=0.001，共 600 步。',
        '- 解码器校准：只更新 LF 解码器，lr=0.0001，共 600 步。',
        '每 200 步完整验证；选择标准预先设为两稀有类 pooled Dice 均值，并要求常见类 Dice 均值下降不超过 0.02。'
        '两组最终均未恢复两类，最佳候选仍为 step0；未作为修复模型采用。'
        '该负结果只覆盖本次冻结范围和 600 步预算，不证明所有重采样/加权训练都无效。',
        '', '| 方法（验证集） | mean Dice | class9 Dice | class19 Dice |', '|---|---:|---:|---:|']
    experiments=[('原始 s2','disc_anchor_valid','qwen'),('分类头校准600步','classifier','qwen'),
        ('解码器校准600步','decoder','qwen'),('顺序编号 v1','anatomical_order_valid','qwen_order'),
        ('顺序编号 + 椎间盘锚定 v2','disc_anchor_valid','qwen_order')]
    for label,d,m in experiments:
        f='valid_step_0600.json' if d in ('classifier','decoder') else 'results.json'
        r=read(OUT/d/f)[m]
        text.append(f'| {label} | {num(r["mean_dice"])} | {num(r["classes"]["9"]["dice"])} | {num(r["classes"]["19"]["dice"])} |')
    text += ['', '**探索性纠错规则（最终未通过测试）：** `utils/rare_anatomical_order.py`。'
        '对预测椎体和椎间盘各自提取连通区域，至少 3 个腰段编号一致，序列和间距通过检查后，'
        '将被错标为第 8 类的第 9 个末端结构恢复到第 9 类。'
        'v2 再用已顺序定位的 T9/T10 椎间盘拟合其上缘，把上方已有 class8 前景重新编号为 class9。'
        '小区域、锚点不足、序列不完整或歧义时保持原预测。只改 8→9、18→19，不增加前景。',
        'v1、v2 是观察验证结果后递进设计的探索性版本；所有阈值固定后才进行下面的一次最终测试。',
        '', '## 4. 冻结规则后的最终测试',
        '全部 481 张 test 切片，检查点保持 s2 最优权重，输入保持 Qwen。没有用 test 选择规则或 checkpoint。'
        '原 test 划分此前已被项目多次评估，因此不是全新盲测集。',
        '', '| 类别/指标 | 原始预测 | v2 纠错后 |', '|---|---:|---:|']
    test=read(OUT/'fixed_final_test/results.json')
    for c in ('9','19'):
        for field in ('dice','pooled_dice','recall','precision','tp','fp'):
            b,a=(test[m]['classes'][c][field] for m in ('qwen','qwen_order'))
            fmt=str if field in ('tp','fp') else num
            text.append(f'| class{c} {field} | {fmt(b)} | {fmt(a)} |')
    text.append(f'| overall mean Dice | {num(test["qwen"]["mean_dice"])} | {num(test["qwen_order"]["mean_dice"])} |')
    text += ['', 'Dice 是与原项目相同的 GT 阳性切片平均；pooled Dice 汇总全部像素，包含 GT 阴性切片上的假阳性。'
        '整体 mean Dice 先在切片内对 GT 阳性类平均，再对切片平均，不能与 pooled Dice 混用。',
        '', '| 测试病例 | 类别 | GT 像素 | TP | FP | pooled Dice |', '|---|---:|---:|---:|---:|---:|']
    by_case={}
    for r in test['qwen_order']['per_sample']:
        case=Path(r['sample']).stem.rsplit('_',2)[0]
        for c,v in r['rare'].items():
            vals=by_case.setdefault((case,c),np.zeros(3,dtype=np.int64))
            vals += [v['tp'],v['gt'],v['pred']]
    for (case,c),(tp,gt,pred) in sorted(by_case.items()):
        if gt or pred: text.append(f'| {case} | {c} | {gt} | {tp} | {pred-tp} | {2*tp/(gt+pred):.4f} |')
    text += ['', '病例级统计包括只出现假阳性的病例，见上表；不可只报告命中病例。',
        '', '## 5. 限制与下一步',
        '- 本次实现恢复的是已有分割区域的编号，遗漏为背景的部分无法凭此方法补回。',
        '- class9 测试阳性只有 1 个病例、class19 只有 2 个。切片不独立，未做显著性检验或广泛泛化承诺。',
        '- 全部 1492 张有标注训练切片的预测未被纠错规则改变；见 `disc_anchor_train/results.json`。因此训练集无害不能证明跨病例安全。',
        '- **不采用本次纠错为默认推理。** 下一阶段优先引入病例/体积上下文，训练实例分割 + 有序编号任务，并在额外稀有类病例上验证；独立新病例不能继续由同一个稀有验证病例替代。',
        '- 原 CPS 在有标注样本上也施加伪标签一致性；它可能与真实标签冲突，但本次没有单独隔离该因果效应。后续可做“有标注用 GT、无标注使用有置信门限的伪标签”消融。',
        '- 若继续研究文本融合，应先测量提示交换敏感性、残差幅度和梯度，再决定是否修改门控；直接强行放大错误文本不具备本次证据支持。',
        '- 原始 train/valid/test 文件、Qwen/GT 提示、旧权重及训练代码未覆盖。两个校准实验写在独立目录。',
        '', '方法来源：分类头/表征解耦的实验动机参考 '
        '[Decoupling Representation and Classifier for Long-Tailed Recognition](https://arxiv.org/abs/1910.09217)。'
        '这里是针对现有分割模型的适配实验，并非原论文复现。伪标签讨论参照 '
        '[Cross Pseudo Supervision](https://arxiv.org/abs/2106.01226)。顺序纠错为本项目实现的启发式方法。',
        '', '## 6. 复现与产物',
        '命令在项目根目录执行，Python 使用 `/home/zhp/.conda/envs/mamba/bin/python`，设置 '
        '`PYTHONPATH=.`、`CUDA_VISIBLE_DEVICES`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。输出目录必须不存在。',
        '```sh',
        'python scripts/audit_prompt_accuracy.py --output paper_review/prompt_accuracy_repeat',
        'python scripts/rare_class_recovery.py --mode diagnose --prompts qwen gt_matched --output paper_review/prompt_swap_repeat',
        'python scripts/rare_class_recovery.py --mode classifier --steps 600 --output paper_review/classifier_repeat',
        'python scripts/rare_class_recovery.py --mode decoder --steps 600 --output paper_review/decoder_repeat',
        'python scripts/rare_class_recovery.py --mode diagnose --diagnostic-split test --prompts qwen --topology --topology-disc --save-predictions --output paper_review/order_test_repeat',
        'python -m unittest scripts.test_prompt_recovery',
        '```',
        '最终预测 PNG 在 `fixed_final_test/predictions/corrected/`，对应未纠错预测在 `baseline/`。'
        '保存格式与 `test_slice` 相同；查看原图叠加时必须先撤销垂直翻转。'
        '每次运行记录协议、初始权重 SHA256、逐切片/逐类指标；最终测试保留执行脚本和纠错源代码快照。',
        '六项针对性测试通过：文本解析、稀有类批次保证、阴性切片假阳性统计、方向变化、缺失锚点回退、椎间盘上缘分离。',
        '最终导出核查：481 张基线 PNG 与原 s2 结果逐像素完全一致；纠错只改 8→9 / 18→19，共 9,263 像素，前景未变。'
        '保存 PNG 重新计算的混淆矩阵与 GPU 报告完全一致，见 `fixed_final_test/saved_prediction_verification.json`。',
        '', '统计核验：本报告仅作描述性比较。已检查多重尝试/选择偏差、病例聚类、样本量、效应量、'
        '相关与因果、泛化范围；无 p 值、功效、回归假设、显著性二分或等效性声明，相关推断项不适用。']
    (OUT/'README.md').write_text('\n'.join(text)+'\n')
    (OUT/'decision.json').write_text(json.dumps(dict(status='NOT_RECOVERED',adopted=False,
        reason='Test class9 TP=0 with 6831 FP; class19 only partially recovered. Validation gain did not generalize.',
        default_inference_changed=False,original_checkpoint_changed=False,test_tuned=False),indent=2))
    # Compact parallel comparison, including negative calibration results.
    with (OUT/'final_class_comparison.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['class','baseline_dice','corrected_dice','baseline_pooled_dice','corrected_pooled_dice','corrected_recall','corrected_precision','corrected_fp'])
        for c in range(1,20):
            b,a=(test[m]['classes'][str(c)] for m in ('qwen','qwen_order'))
            w.writerow([c,b['dice'],a['dice'],b['pooled_dice'],a['pooled_dice'],a['recall'],a['precision'],a['fp']])
    # Standalone scientific figures, not generative images.
    fig,ax=plt.subplots(figsize=(12,4))
    x=np.arange(19); cls=allm['classes']
    ax.bar(x-.18,[cls[str(c)]['precision'] for c in range(1,20)],.36,label='Precision')
    ax.bar(x+.18,[cls[str(c)]['recall'] for c in range(1,20)],.36,label='Recall')
    ax.set_xticks(x,[str(c) for c in range(1,20)]);ax.set_xlabel('Class ID');ax.set_ylim(0,1.05)
    ax.set_title('Qwen structure mentions vs annotated GT | all 4,631 slices');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'prompt_accuracy.png',dpi=180);fig.savefig(OUT/'prompt_accuracy.pdf');plt.close(fig)
    cases={r['case'] for r in rows if r['split']=='test' and set(r['gt']) & {9,19}}
    worst_fp=max(test['qwen_order']['per_sample'],key=lambda r:sum(v['pred']-v['tp'] for v in r['rare'].values()))
    fp_case=Path(worst_fp['sample']).stem.rsplit('_',2)[0]
    cases=sorted(cases|{fp_case})
    fig,axs=plt.subplots(len(cases),4,figsize=(13,4.5*len(cases)),squeeze=False)
    colors={8:np.array([.2,.5,1]),9:np.array([1,.2,.2]),18:np.array([.1,.9,.8]),19:np.array([1,.8,.1])}
    for j,case in enumerate(cases):
        if case==fp_case:
            r=next(r for r in rows if r['sample']==worst_fp['sample'] and r['split']=='test')
        else:
            r=max([r for r in rows if r['case']==case and r['split']=='test'],key=lambda r:sum(r['pixels'].get(str(c),0) for c in (9,19)))
        name=r['sample'];img=np.array(Image.open(ROOT/'test/image'/name));gt=np.array(Image.open(ROOT/'test/label'/name))
        stem=Path(name).stem+'_pred.png'
        b=np.flipud(np.array(Image.open(OUT/'fixed_final_test/predictions/baseline'/stem)))
        a=np.flipud(np.array(Image.open(OUT/'fixed_final_test/predictions/corrected'/stem)))
        for ax,mask,title in zip(axs[j],[None,gt,b,a],['MRI','GT','Baseline','Order + disc anchor']):
            ax.imshow(img,cmap='gray')
            if mask is not None:
                rgba=np.zeros((*mask.shape,4))
                for c,color in colors.items():rgba[mask==c,:3]=color;rgba[mask==c,3]=.65
                ax.imshow(rgba)
            ax.axis('off');ax.set_title(title+'\n'+name,fontsize=9)
    fig.legend(handles=[Patch(color=co,label=f'class {c}') for c,co in colors.items()],loc='lower center',ncol=4)
    fig.tight_layout(rect=[0,.035,1,1]);fig.savefig(OUT/'test_examples.png',dpi=170);plt.close(fig)
    print(OUT/'README.md')


if __name__=='__main__':main()

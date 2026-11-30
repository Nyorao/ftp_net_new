import os
import numpy as np
from PIL import Image
from tqdm import tqdm

# ==================== 1. 路径与模板样式配置 ====================
# 对应你 preprocess_new.py 中的 OUTPUT_ROOT 路径
DATASET_ROOT = "/home/zhp/ftp_net/dateset_spine/spider/slice_png_order"

# 【在此一键切换模板样式】: 
# 'original'         - 原始带有自下而上以及椎管靠右的空间假设模板
# 'spatial_agnostic' - 空间无关提示词（剥离方位词，只描述成分，泛化性更好）
# 'custom'           - 完全由你自定义的简洁/特殊格式模板
TEMPLATE_STYLE = 'custom' 

# ==================== 2. 映射表定义 (连续索引 0-19 版本) ====================
# 对应 preprocess_new.py 转换后的 0-19 连续标签索引进行反向解剖学文本映射
MAPPED_ANATOMY_MAP = {
    11: "intervertebral disc L5/S",  1: "vertebra L5",
    12: "intervertebral disc L4/L5", 2: "vertebra L4",
    13: "intervertebral disc L3/L4", 3: "vertebra L3",
    14: "intervertebral disc L2/L3", 4: "vertebra L2",
    15: "intervertebral disc L1/L2", 5: "vertebra L1",
    16: "intervertebral disc T12/L1", 6: "vertebra T12",
    17: "intervertebral disc T11/T12", 7: "vertebra T11",
    18: "intervertebral disc T10/T11", 8: "vertebra T10",
    19: "intervertebral disc T9/T10", 9: "vertebra T9",
    10: "spinal canal"
}

# 严格按照从下到上的标准解剖学排列顺序 (对应转换后的索引值)
MAPPED_BOTTOM_TO_TOP_ORDER = [11, 1, 12, 2, 13, 3, 14, 4, 15, 5, 16, 6, 17, 7, 18, 8, 19, 9]


# ==================== 3. 自适应自定义文本生成核心函数 ====================

def generate_custom_text(present_labels, style='spatial_agnostic'):
    """
    根据当前切片中存在的解剖学标签，按照设定的自定义模板渲染文本提示词
    """
    # 容错：如果没有任何目标或只有背景
    if len(present_labels) == 0 or (len(present_labels) == 1 and 0 in present_labels):
        return "An MR image of a spine."
    
    # 提取切片中包含的椎体和椎间盘，并按从下到上的顺序排列
    found_parts = [MAPPED_ANATOMY_MAP[l] for l in MAPPED_BOTTOM_TO_TOP_ORDER if l in present_labels]
    parts_str = ", ".join(found_parts)
    
    # 检查是否存在椎管 (spinal canal, 对应连续索引为 10)
    has_canal = 10 in present_labels
    
    # ------------------- 模板样式 1: 原始硬编码模板 -------------------
    if style == 'original':
        if not found_parts:
            text = "An MR image of a spine."
        else:
            text = f"An MR image of a spine, from bottom to top containing {parts_str}"
        
        if has_canal:
            text += " and the spinal canal located on the right side."
        else:
            text += "."
            
    # ------------------- 模板样式 2: 空间无关鲁棒模板 (推荐) -------------------
    elif style == 'spatial_agnostic':
        # 剥离绝对物理方向描述，只陈述切片中存在的解剖学成分清单
        all_components = list(found_parts)
        if has_canal:
            all_components.append(MAPPED_ANATOMY_MAP[10])
        
        if not all_components:
            text = "An MR image of a spine."
        elif len(all_components) == 1:
            text = f"An MR image of a spine containing {all_components[0]}."
        else:
            # "... A, B, and C."
            parts_sentence = ", ".join(all_components[:-1]) + f" and {all_components[-1]}"
            text = f"An MR image of a spine containing {parts_sentence}."
            
    # ------------------- 模板样式 3: 你的高自由度全自定义模板 -------------------
    elif style == 'custom':
        # 【你可以在这里随意修改文本的骨架、前缀或后缀】
        prefix = "Spine MRI sagittal view scan."
        if found_parts:
            components = parts_str
            if has_canal:
                components += " with spinal canal"
            text = f"{prefix} Observed structures: {components}."
        else:
            text = prefix
            
    else:
        raise ValueError(f"未知的模板样式: {style}")
        
    return text


# ==================== 4. 主执行处理流程 ====================

def main():
    modes = ['train', 'valid', 'test']
    print(f"开始执行文本提示词重构程序...")
    print(f"当前选定的提示词模板样式为: 【{TEMPLATE_STYLE}】")
    
    for mode in modes:
        label_dir = os.path.join(DATASET_ROOT, mode, 'label')
        text_dir = os.path.join(DATASET_ROOT, mode, 'text')
        
        if not os.path.exists(label_dir):
            print(f"[跳过] 找不到文件夹 {label_dir}，可能该划分不存在。")
            continue
            
        os.makedirs(text_dir, exist_ok=True)
        
        # 获取全部已有的 2D 标签图像
        label_files = [f for f in os.listdir(label_dir) if f.endswith('.png')]
        print(f"正在为 [{mode}] 集合重新生成文本 (共 {len(label_files)} 个切片)...")
        
        for filename in tqdm(label_files):
            # 读取已完成标签归一化的 2D 标签 (像素值为 0-19)
            lbl_path = os.path.join(label_dir, filename)
            lbl_img = np.array(Image.open(lbl_path))
            
            # 获取当前单张切片中所有的非零类别像素
            present_labels = np.unique(lbl_img)
            
            # 自适应渲染自定义提示词
            text_desc = generate_custom_text(present_labels, style=TEMPLATE_STYLE)
            
            # 保持与图片严格同名，仅改变后缀为 .txt 保存到 text 目录
            base_name = os.path.splitext(filename)[0]
            txt_save_path = os.path.join(text_dir, f"{base_name}.txt")
            
            with open(txt_save_path, 'w', encoding='utf-8') as f:
                f.write(text_desc)

if __name__ == "__main__":
    main()
    print("🎉 所有自定义文本提示词文件重构完成！")
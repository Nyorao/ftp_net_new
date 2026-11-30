import os
import numpy as np
import pywt
from PIL import Image
from tqdm import tqdm

# ==========================================
# 1. 路径与基础配置
# ==========================================
OUTPUT_ROOT_DIR = "/data/zhp/SPIDER/for_ftp_v6"
SUBSETS = ["train", "valid", "test"]
WAVELET_TYPE = "haar"  # 默认使用离散小波变换常用的 haar 小波，也可更换为 bior6.8 等

# ==========================================
# 2. 已转换标签的文本映射表 (对应 0-19 连续索引)
# ==========================================
# 椎间盘原 201-209 已映射为 11-19
# 椎体原 1-9 保持不变
# 椎管原 100 已映射为 10
ANATOMY_TEXT_MAP = {
    11: "intervertebral disc L5/S",   1: "vertebra L5",
    12: "intervertebral disc L4/L5",  2: "vertebra L4",
    13: "intervertebral disc L3/L4",  3: "vertebra L3",
    14: "intervertebral disc L2/L3",  4: "vertebra L2",
    15: "intervertebral disc L1/L2",  5: "vertebra L1",
    16: "intervertebral disc T12/L1", 6: "vertebra T12",
    17: "intervertebral disc T11/T12",7: "vertebra T11",
    18: "intervertebral disc T10/T11",8: "vertebra T10",
    19: "intervertebral disc T9/T10", 9: "vertebra T9"
}

# 从下到上的解剖学逻辑顺序 (使用映射后的新标签)
BOTTOM_TO_TOP_ORDER = [11, 1, 12, 2, 13, 3, 14, 4, 15, 5, 16, 6, 17, 7, 18, 8, 19, 9]

# ==========================================
# 3. 核心处理函数
# ==========================================
def extract_frequency_logic(image_array, wavelet_type):
    """
    集成用户提供的频域处理函数：
    1. 计算 DWT
    2. LL 独立归一化
    3. LH, HL, HH 独立归一化后叠加再归一化
    """
    # 2D 小波变换
    LL, (LH, HL, HH) = pywt.dwt2(image_array, wavelet_type)
    
    # 原始低频分量归一化到 0-255
    LL = (LL - LL.min()) / (LL.max() - LL.min() + 1e-8) * 255
    
    # 高频分量分别归一化
    LH = (LH - LH.min()) / (LH.max() - LH.min() + 1e-8) * 255
    HL = (HL - HL.min()) / (HL.max() - HL.min() + 1e-8) * 255
    HH = (HH - HH.min()) / (HH.max() - HH.min() + 1e-8) * 255
    
    # 高频融合并再次归一化
    merge_hf = HH + HL + LH
    merge_hf = (merge_hf - merge_hf.min()) / (merge_hf.max() - merge_hf.min() + 1e-8) * 255
    
    # 调整回原始图像尺寸（保证不拉伸变形）
    h, w = image_array.shape
    LL_img = Image.fromarray(LL.astype(np.uint8)).resize((w, h), Image.BICUBIC)
    HF_img = Image.fromarray(merge_hf.astype(np.uint8)).resize((w, h), Image.BICUBIC)
    
    return LL_img, HF_img

def generate_adaptive_text(mask_slice):
    """根据切片中实际存在的映射后标签生成动态文本描述"""
    present_labels = np.unique(mask_slice)
    
    # 筛选出当前切片中存在的解剖学结构
    found_parts = [ANATOMY_TEXT_MAP[l] for l in BOTTOM_TO_TOP_ORDER if l in present_labels]
    
    if not found_parts:
        return "An MR image of a spine."
    
    parts_str = ", ".join(found_parts)
    text = f"An MR image of a spine, from bottom to top containing {parts_str}"
    
    # 10 代表映射后的椎管标签 (原 100)
    if 10 in present_labels:
        text += " and the spinal canal located on the right side."
    else:
        text += "."
    return text

# ==========================================
# 4. 主循环执行流水线
# ==========================================
def main():
    print("Phase 2: Starting Frequency Extraction and Text Prompt Generation...")
    
    for subset in SUBSETS:
        img_dir = os.path.join(OUTPUT_ROOT_DIR, subset, "image")
        lbl_dir = os.path.join(OUTPUT_ROOT_DIR, subset, "lable")  # 匹配你的拼写 lable
        
        # 如果一阶段没有产生该子集的数据则跳过
        if not os.path.exists(img_dir):
            print(f"Directory {img_dir} not found, skipping subset '{subset}'.")
            continue
            
        # 定义并创建高低频及文本的目标文件夹
        lf_dir = os.path.join(OUTPUT_ROOT_DIR, subset, "low_frequency")
        hf_dir = os.path.join(OUTPUT_ROOT_DIR, subset, "high_frequency")
        txt_dir = os.path.join(OUTPUT_ROOT_DIR, subset, "text")
        
        os.makedirs(lf_dir, exist_ok=True)
        os.makedirs(hf_dir, exist_ok=True)
        os.makedirs(txt_dir, exist_ok=True)
        
        # 获取所有 2D 切片图像
        img_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]
        print(f"\nProcessing subset [{subset}] - Found {len(img_files)} slices.")
        
        for filename in tqdm(img_files):
            # --- 1. 读取单张图像与标签 ---
            img_path = os.path.join(img_dir, filename)
            lbl_path = os.path.join(lbl_dir, filename)
            
            img_slice = np.array(Image.open(img_path).convert("L"))
            
            # 以防万一，如果对应标签不存在则赋予全0
            if os.path.exists(lbl_path):
                mask_slice = np.array(Image.open(lbl_path))
            else:
                mask_slice = np.zeros_like(img_slice)
                
            # --- 2. 频域处理与保存 ---
            LL_img, HF_img = extract_frequency_logic(img_slice, WAVELET_TYPE)
            
            LL_img.save(os.path.join(lf_dir, filename))
            HF_img.save(os.path.join(hf_dir, filename))
            
            # --- 3. 动态文本生成与保存 ---
            prompt_text = generate_adaptive_text(mask_slice)
            
            base_name = os.path.splitext(filename)[0]
            txt_path = os.path.join(txt_dir, f"{base_name}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(prompt_text)

    print("\nPhase 2 processing completed perfectly!")

if __name__ == "__main__":
    main()
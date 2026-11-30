import os
import numpy as np
import pywt
from PIL import Image
from tqdm import tqdm

def extract_frequency_dwt(image_array):
    """
    使用 DWT 将图像解耦为低频和高频分量，并归一化到 0-255 范围
    """
    # 2D Haar 小波变换
    coeffs = pywt.dwt2(image_array, 'haar')
    LL, (LH, HL, HH) = coeffs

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


def process_frequency_split(split_root_path):
    subsets = ['train', 'valid', 'test']
    
    for subset in subsets:
        print(f"[{subset}] 正在生成高低频图像...")
        img_dir = os.path.join(split_root_path, subset, 'image')
        lf_dir = os.path.join(split_root_path, subset, 'low_frequency')
        hf_dir = os.path.join(split_root_path, subset, 'high_frequency')
        
        if not os.path.exists(img_dir):
            print(f"目录 {img_dir} 不存在，跳过。")
            continue
            
        os.makedirs(lf_dir, exist_ok=True)
        os.makedirs(hf_dir, exist_ok=True)
        
        img_files = [f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        
        for filename in tqdm(img_files, desc=f"Processing {subset}"):
            img_path = os.path.join(img_dir, filename)
            
            # 读取灰度图像
            img = Image.open(img_path).convert('L')
            img_array = np.array(img, dtype=np.float32)
            
            lf_img, hf_img = extract_frequency_dwt(img_array)
            
            lf_img.save(os.path.join(lf_dir, filename))
            hf_img.save(os.path.join(hf_dir, filename))

if __name__ == "__main__":
    # 对 Lumbar Spine V4 也执行相同的操作
    LUMBAR_SPLIT_DIR = '/data/zhp/SPIDER/for_ftp_v6'
    if os.path.exists(LUMBAR_SPLIT_DIR):
        process_frequency_split(LUMBAR_SPLIT_DIR)
        
    print("高低频图像提取完成！")
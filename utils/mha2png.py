import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import time
import os.path as osp
from PIL import Image
import shutil



# 文件夹不存在，则创建文件夹
def mkdir_or_exist(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


# 转换掩码值
def converter_mask(slice_image):
    # 椎管100 -> 10
    # 椎体1-9不变
    # 椎间盘201-209 -> 11-19
    slice_image[slice_image == 100] = 10
    slice_image[slice_image == 201] = 11
    slice_image[slice_image == 202] = 12
    slice_image[slice_image == 203] = 13
    slice_image[slice_image == 204] = 14
    slice_image[slice_image == 205] = 15
    slice_image[slice_image == 206] = 16
    slice_image[slice_image == 207] = 17
    slice_image[slice_image == 208] = 18
    slice_image[slice_image == 209] = 19
    # 32bit-8bit 所有元素转换为无符号8位整数(0-255)
    return np.uint8(slice_image)


# 处理 MHA 文件
def mha2pngs(filename, output_path, mask, masks_path):
    image = sitk.ReadImage(filename)
    # 提取矢状切片
    sagittal_slices = sitk.GetArrayFromImage(image)
    # print(f'image shape {image.GetSize()}  array shape {sagittal_slices.shape}')
    # original_shape = image.GetSize()
    # print(f'{os.path.basename(filename)} original_shape {original_shape}')

    gt = sitk.ReadImage(masks_path)
    gt = sitk.GetArrayFromImage(gt)

    coordinates_one = np.array(list(zip(*np.where(gt == 1)))).mean(axis=0)
    coordinates_three = np.array(list(zip(*np.where(gt == 3)))).mean(axis=0)
    # print(f'1 坐标: {coordinates_one}  3 坐标: {coordinates_three}')
    rotation = False
    if coordinates_one[0] > coordinates_three[0]:
        rotation = True

    # 打印图像维度信息
    print(
        f'Image dimensions: {sagittal_slices.shape}，切片总数: {sagittal_slices.shape[2]},宽: {sagittal_slices.shape[1]},高: {sagittal_slices.shape[0]}')

    # 判定mha文件的形状格式
    flag = 0
    slices = 0
    # 切片数量一定小于宽和高
    if sagittal_slices.shape[2] < sagittal_slices.shape[1] and sagittal_slices.shape[2] < sagittal_slices.shape[0]:
        flag = 2
        slices = sagittal_slices.shape[2]
    elif sagittal_slices.shape[1] < sagittal_slices.shape[2] and sagittal_slices.shape[1] < sagittal_slices.shape[0]:
        flag = 1
        slices = sagittal_slices.shape[1]
    elif sagittal_slices.shape[0] < sagittal_slices.shape[2] and sagittal_slices.shape[0] < sagittal_slices.shape[1]:
        flag = 0
        slices = sagittal_slices.shape[0]
    else:
        print(f'图像维度有问题: {sagittal_slices.shape}, filename: {filename}, 暂不保存')
        return 0

    # 输出文件名前缀
    output_filename = f'{output_path}/{os.path.basename(filename).rstrip(".mha")}'

    # 提取所有矢状位slice
    for i in range(0, slices):
        slice_image = sagittal_slices[:, :, i]
        if flag == 1:
            slice_image = sagittal_slices[:, i, :]
        elif flag == 0:
            slice_image = sagittal_slices[i, :, :]
        # 最终文件输出名
        slice_output_filename = f'{output_filename}_{i:02}_{slices}.png'
        if mask:
            if rotation is True:
                output_image = Image.fromarray(slice_image)
            else:
                output_image = Image.fromarray(slice_image).transpose(Image.FLIP_TOP_BOTTOM)
                # print(f'{output_filename} 翻转')
            output_image.save(slice_output_filename)
            # print(f'slice shape {slice_image.shape}   image shape {output_image.size}')
        else:
            if rotation is True:
                output_image = Image.fromarray(slice_image)
            else:
                # Image.FLIP_TOP_BOTTOM 图像上下翻转
                output_image = Image.fromarray(slice_image).transpose(Image.FLIP_TOP_BOTTOM)
                # print(f'{output_filename} 翻转')
            # 保存灰度图
            plt.imsave(slice_output_filename, output_image, cmap='gray')
            # print(f'slice shape {slice_image.shape}   image shape {output_image.size}')
            # 32bit-8bit
            # "L" 模式表示单通道灰度图像，每个像素具有从0到255范围内的灰度值
            # "P" 模式表示像素映射图像，每个像素具有一个索引，该索引指向调色板中的颜色。
            Image.open(slice_output_filename).convert("L").save(slice_output_filename)
    print(f'图像维度: {sagittal_slices.shape}, 保存至{output_filename}_*.png')



# 遍历文件夹处理mha
def process_mhas(folder_path, output_path, mask, masks_path):
    mkdir_or_exist(output_path)
    # 统计文件总数
    num_files = sum([len(files) for _, _, files in os.walk(folder_path)])

    with tqdm(total=num_files, desc="腰椎mha处理进度") as pbar:
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_path = file
                # if file.endswith('t2.mha') and 'SPACE' not in file:
                # t1 和 t2 全部涵盖进来
                if file.endswith('mha'):
                    # 处理文件
                    file_path = os.path.join(root, file)
                    # 处理操作
                    mha2pngs(file_path, output_path, mask, os.path.join(masks_path, file))

                # 模拟处理的耗时操作
                # time.sleep(1)
                pbar.set_postfix(detail=file_path)
                # 更新进度条
                pbar.update(1)


if __name__ == "__main__":
    images_dir = '/data/zhp/SPIDER/images'
    masks_dir = '/data/zhp/SPIDER/masks'

    out_images_dir = '/data/zhp/SPIDER/for_ftp_v6'
    out_masks_dir = '/data/zhp/SPIDER/for_ftp_v6'
    mkdir_or_exist(out_masks_dir)

    # 构建图像（输入路径，输出路径，是否为mask）
    process_mhas(images_dir, out_images_dir, False, masks_dir)

    # 构建mask
    process_mhas(masks_dir, out_masks_dir, True, masks_dir)
    print("done!")

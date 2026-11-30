import os

import SimpleITK as sitk
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

def mkdir_or_exist(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

def converter_mask(slice_image):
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
    return np.uint8(slice_image)

def mha2pngs(filename, output_path, mask):
    image = sitk.ReadImage(filename)
    sagittal_slices = sitk.GetArrayFromImage(image)
    print(
        f'Image dimensions: {sagittal_slices.shape}，切片总数: {sagittal_slices.shape[2]},宽: {sagittal_slices.shape[1]},高: {sagittal_slices.shape[0]}')

    flag = 0
    slices = 0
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
    output_filename = f'{output_path}/{os.path.basename(filename).rstrip(".mha")}'

    for i in range(0, slices):
        slice_image = sagittal_slices[:, :, i]
        if flag == 1:
            slice_image = sagittal_slices[:, i, :]
        elif flag == 0:
            slice_image = sagittal_slices[i, :, :]
        slice_output_filename = f'{output_filename}_{i}_{slices}.png'
        if mask:
            output_image_array = converter_mask(slice_image)
            if flag == 0:
                output_image = Image.fromarray(output_image_array)
            else:
                output_image = Image.fromarray(output_image_array).transpose(Image.FLIP_TOP_BOTTOM)
            output_image.save(slice_output_filename)
        else:
            if flag == 0:
                output_image = Image.fromarray(slice_image)
            else:
                output_image = Image.fromarray(slice_image).transpose(Image.FLIP_TOP_BOTTOM)
            plt.imsave(slice_output_filename, output_image, cmap='gray')
            Image.open(slice_output_filename).convert("L").save(slice_output_filename)
    print(f'图像维度: {sagittal_slices.shape}, 保存至{output_filename}_*.png')


def process_mhas(folder_path, output_path, mask):
    mkdir_or_exist(output_path)
    num_files = sum([len(files) for _, _, files in os.walk(folder_path)])

    with tqdm(total=num_files, desc="腰椎mha处理进度") as pbar:
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_path = file
                if 't2' in file.lower() and file.lower().endswith('.mha'):
                    file_path = os.path.join(root, file)
                    mha2pngs(file_path, output_path, mask)

                pbar.set_postfix(detail=file_path)
                pbar.update(1)


if __name__ == "__main__":
    images_dir = '/data/zhp/SPIDER/images'
    masks_dir = '/data/zhp/SPIDER/masks'

    out_images_dir = '/data/zhp/SPIDER/preprocessed/Images'
    out_masks_dir = '/data/zhp/SPIDER/preprocessed/GTs'
    mkdir_or_exist(out_images_dir)
    mkdir_or_exist(out_masks_dir)

    process_mhas(images_dir, out_images_dir, False)

    process_mhas(masks_dir, out_masks_dir, True)
    print("done!")

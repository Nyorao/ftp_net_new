import os

import SimpleITK as sitk
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

def mkdir_or_exist(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

# 转换掩码值
def converter_mask(slice_image):
    return np.uint8(slice_image)


def nii2pngs(filename, output_path, mask):
    image = sitk.ReadImage(filename)
    sagittal_slices = sitk.GetArrayFromImage(image)

    print(
        f'Image dimensions: {sagittal_slices.shape}，Z轴: {sagittal_slices.shape[0]},Y轴: {sagittal_slices.shape[1]},X轴: {sagittal_slices.shape[2]}')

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

    output_filename = f'{output_path}/{os.path.basename(filename).rstrip(".nii.gz")}'

    for i in range(0, slices):
        slice_image = sagittal_slices[:, :, i]
        if flag == 1:
            slice_image = sagittal_slices[:, i, :]
        elif flag == 0:
            slice_image = sagittal_slices[i, :, :]
        slice_output_filename = f'{output_filename}_{i}_{slices}.png'
        if mask:
            output_image_array = converter_mask(slice_image)
            output_image = Image.fromarray(output_image_array).transpose(Image.FLIP_TOP_BOTTOM)
            output_image.save(slice_output_filename.replace('mask_c', 'C', 1))
        else:
            output_image = Image.fromarray(slice_image).transpose(Image.FLIP_TOP_BOTTOM)
            plt.imsave(slice_output_filename, output_image, cmap='gray')
            Image.open(slice_output_filename).convert("L").save(slice_output_filename)
    print(f'图像维度: {sagittal_slices.shape}, 保存至{output_filename}_*.png')


def process_niis(folder_path, output_path, mask):
    mkdir_or_exist(output_path)
    num_files = sum([len(files) for _, _, files in os.walk(folder_path)])

    with tqdm(total=num_files, desc="腰椎nii处理进度") as pbar:
        for root, dirs, files in os.walk(folder_path):
            for file in files:

                if file.endswith('nii.gz'):
                    file_path = os.path.join(root, file)
                    nii2pngs(file_path, output_path, mask)

                pbar.set_postfix(detail=file_path)
                pbar.update(1)


if __name__ == "__main__":
    images_dir = '/data/pdf/dataset/spineseg/images'
    masks_dir = '/data/pdf/dataset/spineseg/masks'

    out_images_dir = '/data/pdf/project/pdf_spine_seg_tidy/dataset/spineseg_all/Images'
    out_masks_dir = '/data/pdf/project/pdf_spine_seg_tidy/dataset/spineseg_all/GTs'
    mkdir_or_exist(out_images_dir)
    mkdir_or_exist(out_masks_dir)

    process_niis(images_dir, out_images_dir, False)

    process_niis(masks_dir, out_masks_dir, True)
    print("done!")

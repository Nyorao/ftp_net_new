from PIL import Image
import os
from collections import defaultdict
from tqdm import tqdm
import shutil
import nibabel as nib
import numpy as np
# import SimpleITK as sitk


def move_files_to_directory(folder_path, file_list, dest_directory_path, mask):
    """
    将文件列表中的所有文件移动到指定的目标目录下。

    :param file_list: 包含文件完整路径的列表
    :param dest_directory_path: 目标目录的完整路径
    """
    try:
        # 确保目标目录存在
        if not os.path.exists(dest_directory_path):
            os.makedirs(dest_directory_path)

        for file_name in file_list:
            if mask == False:
                file_name = file_name.replace('mask_c', 'C')
            file_name = f"{folder_path}/{file_name}"
            # 确保文件存在
            if os.path.exists(file_name):
                # 构建目标文件的路径
                filename = os.path.basename(file_name)
                dest_file_path = os.path.join(dest_directory_path, filename)

                # 使用shutil.move移动文件
                shutil.move(file_name, dest_file_path)
                print(f"文件 {filename} 已成功移动到: {dest_file_path}")
            else:
                print(f"文件 {file_name} 不存在，跳过移动。")
    except Exception as e:
        print(f"移动文件时发生错误: {e}")

def list_files(directory):
    all_names = os.listdir(directory)
    # 过滤出仅包含文件的名称
    file_names = [name for name in all_names if os.path.isfile(os.path.join(directory, name))]
    file_names.sort()
    return file_names


def count_unique_pixel_frequencies(folder_path):
    """
    统计文件夹中所有PNG图像的唯一像素值及其在整个文件夹中的总出现次数。

    参数:
    folder_path (str): 包含PNG图像的文件夹路径。

    返回:
    dict: 每个键是像素值，值是在整个文件夹中出现的总次数。
    """
    pixel_dict = defaultdict(int)
    path_dict = defaultdict(list)
    image_count = 0  # 计数已处理的图像数量，用于进度条

    image_list = list_files(folder_path)

    for filename in tqdm(image_list, desc="Processing", unit="image"):
        image_path = os.path.join(folder_path, filename)
        image_count += 1  # 更新已处理图像数量

        # 读取mha文件
        image = nib.load(image_path)
        # 转为numpy数组
        image_data = np.asanyarray(image.dataobj)

        labels = np.unique(image_data)
        # print(labels)
        for i in labels:
            pixel_dict[i] += 1
            path_dict[i].append(filename)

    return dict(pixel_dict), dict(path_dict)


def split_dataset_by_minclass(image_path, gt_path, split_path):
    train_img_path = f"{split_path}/train/image"
    train_gt_path = f"{split_path}/train/label"
    valid_img_path = f"{split_path}/valid/image"
    valid_gt_path = f"{split_path}/valid/label"
    test_img_path = f"{split_path}/test/image"
    test_gt_path = f"{split_path}/test/label"
    if not os.path.exists(split_path):
        os.makedirs(train_img_path)
        os.makedirs(train_gt_path)
        os.makedirs(valid_img_path)
        os.makedirs(valid_gt_path)
        os.makedirs(test_img_path)
        os.makedirs(test_gt_path)
    running_count = 0
    train_num = 0
    valid_num = 0
    test_num = 0
    while True:
        running_count += 1
        print("="*100)
        print(f"正在处理第{running_count}遍")
        print("="*100)

        nii_files = sorted([f for f in os.listdir(gt_path) if f.endswith('.mha')and 't2' in f.lower() ])
        if nii_files:
            pixel_dict, path_dict = count_unique_pixel_frequencies(gt_path)
            # 使用min()函数配合字典推导式找到值最小的键
            min_key = min(pixel_dict, key=pixel_dict.get)

            # 找出要移动的文件列表
            image_list = path_dict[min_key]
            train_size = int(round(0.8 * len(image_list)))

            # 训练集
            print(f'train_size:{train_size}')
            if train_num + train_size > 138:
                train_image_list = image_list[:138 - train_num]
                remaining_images = image_list[138 - train_num:]
                train_num = 138
            else:
                train_image_list = image_list[:train_size]
                remaining_images = image_list[train_size:]
                train_num += train_size
            valid_size = int(round(0.5 * len(remaining_images)))
            print(f'valid_size:{valid_size}')
            # 验证集
            if valid_num + valid_size > 17:
                valid_image_list = remaining_images[:17 - valid_num]
                remaining_images2 = remaining_images[17 - valid_num:]
                valid_num = 17
            else:
                valid_image_list = remaining_images[:valid_size]
                remaining_images2 = remaining_images[valid_size:]
                valid_num += valid_size
            test_size = len(remaining_images2)
            print(f'test_size{test_size}')
            # 测试集
            if test_num + test_size > 17:
                test_image_list = remaining_images2[:17 - test_num]
                test_num = 17
            else:
                test_image_list = remaining_images2
                test_num += test_size

            # 移动到对应的文件夹
            move_files_to_directory(image_path, train_image_list, train_img_path, False)
            move_files_to_directory(gt_path, train_image_list, train_gt_path, True)
            move_files_to_directory(image_path, valid_image_list, valid_img_path, False)
            move_files_to_directory(gt_path, valid_image_list, valid_gt_path, True)
            move_files_to_directory(image_path, test_image_list, test_img_path, False)
            move_files_to_directory(gt_path, test_image_list, test_gt_path, True)
        else:
            print("No PNG files found. quit...")
            break
        # break

# 根据最小类别逆序生成训练集，验证集和测试集，算是分层抽样？
if __name__ == "__main__":
    split_dataset_by_minclass('/public/home/cgy/cgy/cjl/dateset/spider/mha/image',
                              '/public/home/cgy/cgy/cjl/dateset/spider/mha/label',
                              '/public/home/cgy/cgy/cjl/dateset/spider/mha')
    print(1)
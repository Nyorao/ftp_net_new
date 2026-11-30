from PIL import Image
import os
from collections import defaultdict
from tqdm import tqdm
import shutil


def move_files_to_directory(folder_path, file_list, dest_directory_path):
    try:
        if not os.path.exists(dest_directory_path):
            os.makedirs(dest_directory_path)

        for file_name in file_list:
            file_name = f"{folder_path}/{file_name}"
            if os.path.exists(file_name):
                filename = os.path.basename(file_name)
                dest_file_path = os.path.join(dest_directory_path, filename)

                shutil.move(file_name, dest_file_path)
                print(f"文件 {filename} 已成功移动到: {dest_file_path}")
            else:
                print(f"文件 {file_name} 不存在，跳过移动。")
    except Exception as e:
        print(f"移动文件时发生错误: {e}")

def list_files(directory):
    all_names = os.listdir(directory)
    file_names = [name for name in all_names if os.path.isfile(os.path.join(directory, name))]
    file_names.sort()
    return file_names


def count_unique_pixel_frequencies(folder_path):
    pixel_dict = defaultdict(int)
    path_dict = defaultdict(list)
    image_count = 0

    image_list = list_files(folder_path)

    for filename in tqdm(image_list, desc="Processing", unit="image"):
        image_path = os.path.join(folder_path, filename)
        image_count += 1

        with Image.open(image_path).convert('L') as img:
            seen_pixels = set()
            for pixel in img.getdata():
                if pixel not in seen_pixels:
                    pixel_dict[pixel] += 1
                    path_dict[pixel].append(filename)
                    seen_pixels.add(pixel)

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
    while True:
        running_count += 1
        print("="*100)
        print(f"正在处理第{running_count}遍")
        print("="*100)

        png_files = sorted([f for f in os.listdir(gt_path) if f.endswith('.png')])
        if png_files:
            pixel_dict, path_dict = count_unique_pixel_frequencies(gt_path)
            min_key = min(pixel_dict, key=pixel_dict.get)

            image_list = path_dict[min_key]
            train_size = int(0.8 * len(image_list))
            valid_test_size = int(0.1 * len(image_list))
            train_image_list = image_list[:train_size]
            remaining_images = image_list[train_size:]
            valid_image_list = remaining_images[:valid_test_size]
            test_image_list = remaining_images[valid_test_size:]

            move_files_to_directory(image_path, train_image_list, train_img_path)
            move_files_to_directory(gt_path, train_image_list, train_gt_path)
            move_files_to_directory(image_path, valid_image_list, valid_img_path)
            move_files_to_directory(gt_path, valid_image_list, valid_gt_path)
            move_files_to_directory(image_path, test_image_list, test_img_path)
            move_files_to_directory(gt_path, test_image_list, test_gt_path)
        else:
            print("No PNG files found. quit...")
            break

if __name__ == "__main__":
    # split_dataset_by_minclass('/data/pdf/project/pdf_spine_seg_tidy/dataset/spineseg_all/Images',
    #                           '/data/pdf/project/pdf_spine_seg_tidy/dataset/spineseg_all/GTs',
    #                           '/data/pdf/project/pdf_spine_seg_tidy/dataset/spineseg_all_split')
    # print('done')
    split_dataset_by_minclass('/data/zhp/SPIDER/preprocessed/Images',
                              '/data/zhp/SPIDER/preprocessed/GTs',
                              '/data/zhp/SPIDER/for_ftp_v7')
    print('done')
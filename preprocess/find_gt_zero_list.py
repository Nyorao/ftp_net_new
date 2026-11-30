from PIL import Image
import os
from tqdm import tqdm

def scan_and_delete_gt_yes_images_no(image_dir, gt_dir):
    image_files = os.listdir(image_dir)
    gt_files = os.listdir(gt_dir)

    if len(image_files) != len(gt_files):
        print("Error: Images and GTs directories do not have the same number of files.")
        return

    for file in tqdm(gt_files, desc="Processing images"):
        image_path = os.path.join(image_dir, file)
        gt_path = os.path.join(gt_dir, file)

        if os.path.isfile(gt_path) and gt_path.endswith(('.png', '.jpg', '.jpeg')):
            try:
                img = Image.open(image_path)
                img_pixels = img.load()
                gt = Image.open(gt_path)
                gt_pixels = gt.load()

                count_gt = 0
                count_img = 0

                for i in range(gt.size[0]):
                    for j in range(gt.size[1]):
                        if gt_pixels[i, j] > 0:
                            count_gt += 1
                            if img_pixels[i, j] < 10:
                                count_img += 1

                if count_gt == count_img:
                    print(f"Deleting: {image_path}")
                    print(f"Deleting: {gt_path}")
                    os.remove(image_path)
                    os.remove(gt_path)

            except Exception as e:
                print(f"Error processing {gt_path}:{image_path}: {e}")
        else:
            print(f"Skipping {gt_path}, not a valid image file.")

if __name__ == "__main__":
    scan_and_delete_gt_yes_images_no('/data/zhp/SPIDER/preprocessed/Images',
                                     '/data/zhp/SPIDER/preprocessed/GTs')

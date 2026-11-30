import numpy as np
from PIL import Image
import pywt
import argparse
import os

from tqdm import tqdm

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', default='/public/home/cgy/cgy/cjl/dateset/spineseg/slice_png/train/image')
    parser.add_argument('--L_path', default='/public/home/cgy/cgy/cjl/dateset/spineseg/slice_png/train/low_frequency')
    parser.add_argument('--H_path', default='/public/home/cgy/cgy/cjl/dateset/spineseg/slice_png/train/high_frequency')
    parser.add_argument('--wavelet_type', default='haar', help='haar, db2, bior1.5, bior2.4, coif1, dmey')
    parser.add_argument('--if_RGB', default=False)
    args = parser.parse_args()

    if not os.path.exists(args.L_path):
        os.mkdir(args.L_path)
    if not os.path.exists(args.H_path):
        os.mkdir(args.H_path)

    files = sorted(os.listdir(args.image_path))
    for i in tqdm(files, desc="Processing images"):
        image_path = os.path.join(args.image_path, i)
        L_path = os.path.join(args.L_path, i)
        H_path = os.path.join(args.H_path, i)

        # img = Image.open(image_path)
        # print(img.mode)
        # break

        if args.if_RGB:
            image = Image.open(image_path).convert('L')
            print("convert")
        else:
            image = Image.open(image_path)
        image = np.array(image)

        LL, (LH, HL, HH) = pywt.dwt2(image, args.wavelet_type)
        LL = (LL - LL.min()) / (LL.max() - LL.min()) * 255
        LL = Image.fromarray(LL.astype(np.uint8))
        LL.save(L_path)

        LH = (LH - LH.min()) / (LH.max() - LH.min()) * 255
        HL = (HL - HL.min()) / (HL.max() - HL.min()) * 255
        HH = (HH - HH.min()) / (HH.max() - HH.min()) * 255

        merge1 = HH + HL + LH
        merge1 = (merge1-merge1.min()) / (merge1.max()-merge1.min()) * 255
        merge1 = Image.fromarray(merge1.astype(np.uint8))
        merge1.save(H_path)
    print("------------------++finall++----------------------")

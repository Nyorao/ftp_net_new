import os

import numpy as np
from matplotlib import pyplot as plt
from monai.transforms import (
    Compose,
    Lambdad,
    NormalizeIntensityd,
    RandCoarseShuffled,
    RandRotated,
    RandZoomd,
    Resized,
    ToTensord,
    LoadImaged,
    EnsureChannelFirstd,
    CropForegroundd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandAffined,
    RandGridDistortiond,
)
from monai.networks import one_hot
from torch.utils.data import DataLoader, Dataset
import torch
import itertools
from torch.utils.data.sampler import Sampler
import SimpleITK as sitk
from PIL import Image
from transformers import AutoTokenizer


def read_mha(image_path, label_path):
    """
    :param image_path:
    :param label_path:
    :return: image label shape[w, h, d]
    """
    image = sitk.ReadImage(image_path)
    label = sitk.ReadImage(label_path)
    image_array = sitk.GetArrayFromImage(image)
    label_array = sitk.GetArrayFromImage(label)
    if (
        image_array.shape[0] < image_array.shape[1]
        and image_array.shape[0] < image_array.shape[2]
    ):
        image_array = image_array.transpose(1, 2, 0)
        label_array = label_array.transpose(1, 2, 0)
    elif (
        image_array.shape[1] < image_array.shape[0]
        and image_array.shape[1] < image_array.shape[2]
    ):
        image_array = image_array.transpose(0, 2, 1)
        label_array = label_array.transpose(0, 2, 1)
    return image_array, label_array


# 自定义选择函数，确保有最小裁剪区域
def custom_select_fn(x):
    if (x > 0).sum() == 0:  # 如果图像全 0
        return np.ones_like(x, dtype=bool)  # 将整个图像视为前景
    return x > 0  # 否则，按正常逻辑选择前景


# 数据集装配类
class Spider_dataset(Dataset):
    def __init__(
        self,
        image_path=None,
        mode="train",
        image_size=None,
        num_classes=20,
        tokenizer=None,
        image_path_one=None,
        mask_path_one=None,
        text_path_one=None,
        text_length=None,
        text_subdir="text",
        strict_text=None,
        augmentation=None,
        labeled_count=None,
        label_grid="legacy",
        train_aug="legacy",
    ):

        super(Spider_dataset, self).__init__()
        # 深度: 8 - 50
        if image_size is None:
            image_size = 224
        self.image_size = [image_size, image_size]
        self.mode = mode
        self.mask_path = image_path
        self.image_path = image_path
        self.text_path = image_path
        self.num_classes = num_classes
        self.augmentation = dict(augmentation or {})
        self.labeled_count = labeled_count
        if self.augmentation and mode == "train" and labeled_count is None:
            raise ValueError("Augmentation experiments require the unchanged labeled_count")
        if label_grid not in ("legacy", "exact") or train_aug not in ("legacy", "v2"):
            raise ValueError(f"Invalid label_grid={label_grid!r} or train_aug={train_aug!r}")
        # exact: labels share the half-pixel-centred grid of the bicubic images.
        self.label_mode = "nearest-exact" if label_grid == "exact" else "nearest"
        self.train_aug_v2 = None
        if mode == "train" and train_aug == "v2":
            if labeled_count is None:
                raise ValueError("train_aug v2 requires labeled_count")
            from dataset.train_aug import TrainAugV2
            self.train_aug_v2 = TrainAugV2(self.image_size, label_grid)
        self.rare_preserver = None
        if mode == "train" and self.augmentation.get("rare_preserve", False):
            from dataset.rare_augmentation import RarePreservingAugment
            self.rare_preserver = RarePreservingAugment(
                self.image_size,
                crop_probability=self.augmentation.get("context_crop_probability", 0.0),
                min_retention=self.augmentation.get("min_retention", 0.7),
                retries=self.augmentation.get("retries", 3),
                label_mode=self.label_mode)
        self.text2_dropout = float(self.augmentation.get("text2_dropout", 0.0))
        if not 0 <= self.text2_dropout <= 1:
            raise ValueError("text2_dropout must be in [0, 1]")
        self.image_path_one = image_path_one
        self.mask_path_one = mask_path_one
        self.text_path_one = text_path_one
        self.text_length = text_length
        self.strict_text = (text_subdir != "text") if strict_text is None else strict_text
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer, trust_remote_code=True
        )
        if mode == "train":
            self.image_list = sorted(os.listdir(f"{image_path}/train/image"))
            self.image_path = f"{image_path}/train/image"
            self.lf_path = f"{image_path}/train/low_frequency"
            self.hf_path = f"{image_path}/train/high_frequency"
            self.mask_path = f"{image_path}/train/label"
            self.text_path=f"{image_path}/train/{text_subdir}"
        elif mode == "valid":
            self.image_list = sorted(os.listdir(f"{image_path}/valid/image"))
            self.image_path = f"{image_path}/valid/image"
            self.lf_path = f"{image_path}/valid/low_frequency"
            self.hf_path = f"{image_path}/valid/high_frequency"
            self.mask_path = f"{image_path}/valid/label"
            self.text_path=f"{image_path}/valid/{text_subdir}"
        elif mode == "test":
            self.image_list = sorted(os.listdir(f"{image_path}/test/image"))
            self.image_path = f"{image_path}/test/image"
            self.lf_path = f"{image_path}/test/low_frequency"
            self.hf_path = f"{image_path}/test/high_frequency"
            self.mask_path = f"{image_path}/test/label"
            self.text_path=f"{image_path}/test/{text_subdir}"
        else:
            self.image_list = sorted(os.listdir(f"{image_path}/predict/image"))
            self.image_path = f"{image_path}/predict/image"
            self.mask_path = f"{image_path}/predict/label"
            self.text_path=f"{image_path}/predict/{text_subdir}"
        
        if self.strict_text and mode != "predict":
            missing = [name for name in self.image_list if not os.path.isfile(
                os.path.join(self.text_path, os.path.splitext(name)[0] + ".txt"))]
            if missing:
                raise FileNotFoundError(
                    f"Missing {len(missing)} text2 files in {self.text_path}: {missing[:5]}")

        #尝试对小样本进行数据增强
        self.rare_classes = [9, 19]
        self.rare_flags = np.zeros(len(self.image_list), dtype=np.bool_)
        self.rare_indices = []
        if self.mode == "train":
            print("Scanning training labels for class 9/19 ...")

            for idx, file_name in enumerate(self.image_list):
                # New experiments never consult hidden GT for augmentation selection.
                if (self.augmentation or self.train_aug_v2) and idx >= self.labeled_count:
                    continue
                label_path = os.path.join(self.mask_path, file_name)

                try:
                    label_img = sitk.ReadImage(label_path)
                    label_arr = sitk.GetArrayFromImage(label_img)

                    has_rare = np.isin(
                        label_arr,
                        self.rare_classes
                    ).any()

                    self.rare_flags[idx] = has_rare

                    if has_rare:
                        self.rare_indices.append(idx)

                except Exception as e:
                    print(
                        f"[Warning] Failed to read label: "
                        f"{label_path}, error={e}"
                    )

            print(
                f"Total training samples: {len(self.image_list)}"
            )
            print(
                f"Rare-class samples (class 9/19): "
                f"{len(self.rare_indices)}"
            )
        if self.train_aug_v2 is not None:
            from dataset.train_aug import check_frequency_files
            middle = self.image_list[len(self.image_list) // 2]
            check_frequency_files({"image": os.path.join(self.image_path, middle),
                                   "lf": os.path.join(self.lf_path, middle),
                                   "hf": os.path.join(self.hf_path, middle)})

    def __len__(self):

        if self.mode == "predict":
            return 1
        else:
            return len(self.image_list)

    def __getitem__(self, idx):
        # 数据转换操作初始化
        # image_trans = self.image_transform(self.image_size)
        is_rare = False

        if self.mode == "train":
            is_rare = bool(self.rare_flags[idx])

        rng = np.random
        if self.train_aug_v2 is None:
            image_trans = self.image_transform(
                self.image_size,
                rare=is_rare
            )
        else:
            # The torch RNG is seeded in the main process and, by DataLoader, in
            # every worker; it advances from sample to sample and epoch to epoch.
            rng = np.random.RandomState(int(torch.randint(2**31, (1,))))
        text_path=None

        if self.mode == "predict":
            image_path = self.image_path_one
            label_path = self.mask_path_one
            text_path=self.text_path_one
            current_file_name = "predict_item"
        else:
            image_path = os.path.join(self.image_path, self.image_list[idx])
            lf_path = os.path.join(self.lf_path, self.image_list[idx])
            hf_path = os.path.join(self.hf_path, self.image_list[idx])
            label_path = os.path.join(self.mask_path, self.image_list[idx])
            current_file_name = self.image_list[idx]
            case_name = os.path.splitext(current_file_name)[0] 
            text_path = os.path.join(self.text_path, f"{case_name}.txt")

        paths = {"image": image_path, "lf": lf_path, "hf": hf_path, "label": label_path}
        aug_info = dict(aug_crop=False, rare_aug_fallback=False,
                        rare_retention_ratio=1.0, rare_aug_attempts=0)
        use_preserver = self.mode == "train" and is_rare and self.rare_preserver is not None
        if use_preserver:
            data, aug_info = self.rare_preserver(paths, seed=int(rng.randint(2**31)))
            if self.train_aug_v2 is not None:  # plain tensors, so mixed batches collate
                data = {key: value.as_tensor() for key, value in data.items()}
        elif self.train_aug_v2 is not None:
            data = self.train_aug_v2(paths, labeled=idx < self.labeled_count, rng=rng)
        else:
            data = image_trans(paths)
        image = data["image"]
        lf = data["lf"]
        hf = data["hf"]
        label_mask = data["label"]
        
        if os.path.exists(text_path):
            with open(text_path, 'r', encoding='utf-8') as f:
                prompt2_text = f.read().replace('\n', ' ').strip()
        else:
            if self.strict_text:
                raise FileNotFoundError(f"Missing text2: {text_path}")
            prompt2_text = "Clinical description missing."
        if self.strict_text and not prompt2_text:
            raise ValueError(f"Empty text2: {text_path}")

        from dataset.rare_augmentation import choose_text2
        prompt2_text, text2_dropped = choose_text2(
            prompt2_text, self.mode == "train", aug_info["aug_crop"],
            self.text2_dropout, rng)
        sample = {
            "image": image,
            "lf": lf,
            "hf": hf,
            "label": label_mask.to(torch.int),
            "file_name": self.image_list[idx],
        }

        
        text = self.generate_text_encode(
            label_mask.squeeze(0).cpu().detach().numpy().astype(np.uint8),
            prompt2=prompt2_text
        )
        sample["text"] = text
        if self.augmentation:
            sample.update(aug_info)
            sample["text2_dropped"] = text2_dropped
            sample["rare_aug_applied"] = use_preserver
        return sample

    # 图片格式转换
    # todo,后续可以搞一些其他的数据增强
    def image_transform(self, image_size=None,rare=False):
        if self.mode == "train":
            if rare:
                trans = Compose([
                    LoadImaged(
                        ["image", "lf", "hf", "label"],
                        reader="PILReader"
                    ),

                    EnsureChannelFirstd(
                        ["image", "lf", "hf", "label"]
                    ),

                    # ---------------------------
                    # rare class: stronger spatial augmentation
                    # ---------------------------
                    RandAffined(
                        ["image", "lf", "hf", "label"],
                        prob=0.7,
                        translate_range=(0.1, 0.1),
                        rotate_range=(0.15, 0.15),
                        shear_range=(0.05, 0.05),
                        scale_range=(0.1, 0.1),
                        mode=(
                            "bilinear",
                            "bilinear",
                            "bilinear",
                            "nearest"
                        ),
                        padding_mode="border",
                    ),

                    # 小概率 grid deformation
                    RandGridDistortiond(
                        ["image", "lf", "hf", "label"],
                        num_cells=16,
                        distort_limit=(-0.1, 0.1),
                        padding_mode="zeros",
                        mode=[
                            "bilinear",
                            "bilinear",
                            "bilinear",
                            "nearest"
                        ],
                        prob=0.2,
                    ),

                    # ---------------------------
                    # intensity augmentation
                    # 只处理原始 image
                    # ---------------------------
                    RandGaussianNoised(
                        ["image"],
                        prob=0.3
                    ),

                    RandGaussianSmoothd(
                        ["image"],
                        prob=0.15
                    ),

                    Resized(
                        ["image"],
                        spatial_size=image_size,
                        mode="bicubic"
                    ),

                    Resized(
                        ["lf"],
                        spatial_size=image_size,
                        mode="bicubic"
                    ),

                    Resized(
                        ["hf"],
                        spatial_size=image_size,
                        mode="bicubic"
                    ),

                    Resized(
                        ["label"],
                        spatial_size=image_size,
                        mode=self.label_mode
                    ),

                    NormalizeIntensityd(
                        ["image"],
                        channel_wise=True
                    ),

                    NormalizeIntensityd(
                        ["lf"],
                        channel_wise=True
                    ),

                    NormalizeIntensityd(
                        ["hf"],
                        channel_wise=True
                    ),

                    ToTensord(
                        ["image", "lf", "hf", "label"]
                    ),
                ])
            else:
                trans = Compose(
                    [
                        LoadImaged(["image", "lf", "hf", "label"], reader="PILReader"),
                        EnsureChannelFirstd(["image", "lf", "hf", "label"]),
                        RandGaussianNoised(["image"], prob=0.4),  # 高斯噪声
                        RandGaussianSmoothd(["image"], prob=0.0),  # 高斯模糊，修改点原始为0.4
                        RandAffined(
                            ["image", "lf", "hf", "label"],
                            prob=0.4,
                            translate_range=(0.1, 0.1),  # 平移范围
                            rotate_range=(0.1, 0.1),  # 旋转角度范围
                            shear_range=(0.1, 0.1),  # 剪切范围
                            scale_range=(0.1, 0.1),  # 缩放比例范围
                            mode=("bilinear", "bilinear", "bilinear", "nearest"),
                        ),
                        RandGridDistortiond(
                            ["image", "lf", "hf", "label"],
                            num_cells=20,
                            distort_limit=(-0.2, 0.2),
                            padding_mode="zeros",
                            mode=["bilinear", "bilinear", "bilinear", "nearest"],
                            prob=0,##原始为0.7
                        ),
                        # 调整图像的尺寸为指定的image_size，使用的插值方式是双三次插值
                        Resized(["image"], spatial_size=image_size, mode="bicubic"),
                        Resized(["lf"], spatial_size=image_size, mode="bicubic"),
                        Resized(["hf"], spatial_size=image_size, mode="bicubic"),
                        # 调整标签的尺寸为指定的image_size，使用的插值方式是最近邻插值
                        Resized(["label"], spatial_size=image_size, mode=self.label_mode),
                        # 根据nnunet算出来的值进行归一化，nonzero=True表示对非0像素进行归一化
                        NormalizeIntensityd(["image"], channel_wise=True),
                        NormalizeIntensityd(["lf"], channel_wise=True),
                        NormalizeIntensityd(["hf"], channel_wise=True),
                        ToTensord(["image", "lf", "hf", "label"]),
                    ]
                )
        else :
            trans = Compose(
                [
                    LoadImaged(["image", "lf", "hf", "label"], reader="PILReader"),
                    EnsureChannelFirstd(["image", "lf", "hf", "label"]),
                    # 调整图像的尺寸为指定的image_size，使用的插值方式是双三次插值
                    Resized(["image"], spatial_size=image_size, mode="bicubic"),
                    Resized(["lf"], spatial_size=image_size, mode="bicubic"),
                    Resized(["hf"], spatial_size=image_size, mode="bicubic"),
                    # 根据nnunet算出来的值进行归一化，nonzero=True表示对非0像素进行归一化
                    NormalizeIntensityd(["image"], channel_wise=True),
                    NormalizeIntensityd(["lf"], channel_wise=True),
                    NormalizeIntensityd(["hf"], channel_wise=True),
                    ToTensord(["image", "lf", "hf", "label"]),
                ]
            )

        return trans

    def generate_text_encode(self, label, prompt2):
        prompt = "An MR image of a spine, from bottom to top containing intervertebral disc L5/S, vertebra L5, intervertebral disc L4/L5, vertebra L4, intervertebral disc L3/L4, vertebra L3, intervertebral disc L2/L3, vertebra L2, intervertebral disc L1/L2, vertebra L1, intervertebral disc T12/L1, vertebra T12, intervertebral disc T11/T12, vertebra T11, intervertebral disc T10/T11, vertebra T10, intervertebral disc T9/T10, vertebra T9 and the spinal canal located on the right side."
        # print(f'p1:{prompt}')
        token_output = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.text_length,  # 最长104
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        # prompt2='An MR image of a spine, with primary focus on the most challenging anatomical regions: intervertebral disc T9/T10, vertebra T9, intervertebral disc L5/S1, vertebra L5, and intervertebral disc L4/L5.'
        # print(f'p2:{prompt2}')
        token_output2 = self.tokenizer(
            prompt2,
            padding="max_length",
            max_length=self.text_length,  # 最长104
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        token, mask = token_output["input_ids"], token_output["attention_mask"]
        token2, mask2 = token_output2["input_ids"], token_output2["attention_mask"]
        # print(mask)
        # print(prompt, torch.sum(mask == 1).item())
        text = {
            "input_ids": token.squeeze(dim=0),
            "attention_mask": mask.squeeze(dim=0),
            "input_ids2": token2.squeeze(dim=0),
            "attention_mask2": mask2.squeeze(dim=0),
        }
        return text

    # 文本格式转换
    def text_transform(self):
        # 将数据转换为PyTorch的Tensor格式
        return Compose(ToTensord(["input_ids", "attention_mask"]))


class TwoStreamBatchSampler(Sampler):
    """Iterate two sets of indices

    An 'epoch' is one iteration through the primary indices.
    During the epoch, the secondary indices are iterated through
    as many times as needed.
    """

    def __init__(
        self, primary_indices, secondary_indices, batch_size, secondary_batch_size,rare_indices=None,rare_weight=3.0,
    ):
        self.primary_indices = primary_indices
        self.secondary_indices = secondary_indices

        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = batch_size - secondary_batch_size

        self.rare_indices = set(rare_indices or [])
        self.rare_weight = rare_weight

        assert len(self.primary_indices) >= self.primary_batch_size > 0
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0

    def weighted_primary_sampling(self):

        indices = np.array(
            self.primary_indices,
            dtype=np.int64
        )

        weights = np.ones(
            len(indices),
            dtype=np.float64
        )

        for i, idx in enumerate(indices):
            if idx in self.rare_indices:
                weights[i] = self.rare_weight

        weights = weights / weights.sum()

        sampled = np.random.choice(
            indices,
            size=len(indices),
            replace=True,
            p=weights,
        )

        return sampled
    def __iter__(self):

        primary_iter = iter(
            self.weighted_primary_sampling()
        )

        secondary_iter = iterate_eternally(
            self.secondary_indices
        )

        return (
            primary_batch + secondary_batch
            for (
                primary_batch,
                secondary_batch
            ) in zip(
                grouper(
                    primary_iter,
                    self.primary_batch_size
                ),
                grouper(
                    secondary_iter,
                    self.secondary_batch_size
                ),
            )
        )

    def __len__(self):
        return len(self.primary_indices) // self.primary_batch_size


def iterate_once(iterable):
    return np.random.permutation(iterable)


def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)

    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    "Collect data into fixed-length chunks or blocks"
    # grouper('ABCDEFG', 3) --> ABC DEF"
    args = [iter(iterable)] * n
    return zip(*args)


class MultiEpochsDataLoader(torch.utils.data.DataLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._DataLoader__initialized = False
        self.batch_sampler = _RepeatSampler(self.batch_sampler)
        self._DataLoader__initialized = True
        self.iterator = super().__iter__()

    def __len__(self):
        return len(self.batch_sampler.sampler)

    def __iter__(self):
        for i in range(len(self)):
            yield next(self.iterator)


class _RepeatSampler(object):
    """Sampler that repeats forever.
    Args:
        sampler (Sampler)
    """

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            yield from iter(self.sampler)

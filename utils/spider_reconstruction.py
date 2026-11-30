"""Restore this repository's ordered SPIDER PNGs to reference MHA geometry.

The legacy ordered dataset uses a label-derived superior/inferior orientation.
The reference must therefore be the corresponding GT label volume for this
offline evaluation protocol, not an arbitrary MR intensity volume.
"""
from pathlib import Path
import re

import numpy as np
from PIL import Image
import SimpleITK as sitk


def reconstruct(input_folder, file_name, reference, png_layout="prediction"):
    if png_layout not in ("prediction", "dataset"):
        raise ValueError("png_layout must be prediction or dataset")
    volume = sitk.GetArrayFromImage(reference)
    axis = int(np.argmin(volume.shape))
    if sum(size == volume.shape[axis] for size in volume.shape) != 1:
        raise ValueError("Ambiguous slice axis")
    one, three = np.where(volume == 1)[0], np.where(volume == 3)[0]
    if not len(one) or not len(three):
        raise ValueError("Legacy orientation requires reference labels 1 and 3")
    rotation = one.mean() > three.mean()
    suffix = "_pred" if png_layout == "prediction" else ""
    pattern = re.compile(re.escape(Path(file_name).stem) + r"_(\d+)_(\d+)" + suffix + r"\.png$")
    slices = {}
    for path in Path(input_folder).iterdir():
        match = pattern.fullmatch(path.name)
        if match:
            index, count = map(int, match.groups())
            if count != volume.shape[axis] or index in slices:
                raise ValueError(f"Invalid or duplicate slice: {path}")
            slices[index] = path
    if set(slices) != set(range(volume.shape[axis])):
        raise ValueError(f"Incomplete slices for {file_name}: {sorted(slices)}")
    result = np.zeros(volume.shape, dtype=np.uint8)
    for index, path in sorted(slices.items()):
        data = np.asarray(Image.open(path))
        # test_slice saves flipud(prediction.T); PILReader already swapped axes,
        # so the transpose restores PNG axes and only flipud must be undone.
        if png_layout == "prediction":
            data = data[::-1]
        if not rotation:
            data = data[::-1]
        target = [slice(None)] * 3
        target[axis] = index
        if data.shape != result[tuple(target)].shape:
            raise ValueError(f"Unexpected slice dimensions: {path}: {data.shape}")
        if not np.isin(data, np.arange(20)).all():
            raise ValueError(f"Unexpected label IDs: {path}")
        result[tuple(target)] = data
    image = sitk.GetImageFromArray(result)
    image.CopyInformation(reference)
    return image


def pngs2mha(input_folder, output_path, file_name, original_mha, png_layout="prediction"):
    image = reconstruct(input_folder, file_name, original_mha, png_layout)
    Path(output_path).mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(Path(output_path) / file_name))
    return image

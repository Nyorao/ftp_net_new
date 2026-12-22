"""Inference options: legacy identity, label-grid inversion, ensemble, 3D clean-up, comparison script."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from monai.transforms import Compose, Randomizable
from PIL import Image
from scipy.ndimage import zoom

from dataset.dataset_frequency_text import Spider_dataset
from utils.inference_ops import (InferenceOptions, eval_loader, native_to_network, network_probabilities,
                                 predict_native)
from utils.png2mha_evaluate_order import VolumeEvaluator, evaluator_from_config, remove_small_components
from utils.utils import test_slice as run_slice  # alias: keep pytest from collecting it

TEXT_KEYS = ("input_ids", "attention_mask", "input_ids2", "attention_mask2")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)


class TwoBranchNet(torch.nn.Module):
    """Fixed logits with the calling convention of model.model_ftp.CPS."""

    def __init__(self, logits1, logits2=None):
        super().__init__()
        self.logits1, self.logits2 = logits1, logits2

    def forward(self, data, step=1, training=True):
        if step == 2:
            assert training and data.shape[1] == 2 and (data[:, 1] == 3).all()  # cat([image, hf])
            return torch.zeros_like(self.logits2), self.logits2                 # (out, out_pixel)
        assert not training and (data[0][:, 1] == 2).all()                      # cat([image, lf])
        return torch.zeros_like(self.logits1), self.logits1


def run(net, label, size, folder=None, **options):
    inputs = [torch.full((1, 1, size, size), float(v)) for v in (1, 2, 3)]
    text = {k: torch.ones(1, 4, dtype=torch.long) for k in TEXT_KEYS}
    kw = {"options": InferenceOptions(**options)} if options else {}
    return run_slice(*inputs, label, text, net, 20, patch_size=[size, size], test_save_path=folder,
                     case="1_t2_0_5.png", compute_metrics=False, return_counts=True, **kw)[1]


def original_png(logits, shape, size):
    """The prediction code of test_slice before the options existed."""
    out = torch.argmax(torch.softmax(logits, dim=1), dim=1).squeeze(0).numpy()
    if shape != (size, size):
        out = zoom(out, (shape[0] / size, shape[1] / size), order=0)
    return np.flipud(np.transpose(out.astype(np.uint8), (1, 0)))


@pytest.mark.parametrize("shape", [(73, 41), (32, 32), (20, 50)])
def test_default_is_identical_to_original(tmp_path, shape):
    logits = torch.randn(1, 20, 32, 32, generator=torch.Generator().manual_seed(0))
    run(TwoBranchNet(logits), torch.zeros(1, 1, *shape), 32, str(tmp_path))
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path / "1_t2_0_5_pred.png")),
                                  original_png(logits, shape, 32))


def test_config_defaults_and_validation():
    assert InferenceOptions.from_config(SimpleNamespace()) == InferenceOptions("legacy", 0.0, "legacy")
    for bad in (dict(upsample="bilinear"), dict(ensemble=1.5), dict(label_grid="half")):
        with pytest.raises(ValueError):
            InferenceOptions(**bad)


def slice_label(height=640, width=430):
    """Tilted vertebra-like blocks separated by thin discs, plus a canal."""
    y, x = np.mgrid[:height, :width].astype(float)
    label = np.zeros((height, width), np.uint8)
    for k in range(8):
        position = y + 0.1 * (x - 180) * np.sin(k + 1) - (30 + 72 * k)
        inside = np.abs(x - 180) < 60 + 4 * k
        label[inside & (position >= 0) & (position < 55)] = 8 - k
        label[inside & (position >= 57) & (position < 68)] = 18 - k
    label[np.abs(x - 290 - 10 * np.sin(y / 90)) < 14] = 10
    return label


def mean_dice(prediction, label):
    return np.mean([2 * np.sum((prediction == c) & (label == c)) / (np.sum(prediction == c) + np.sum(label == c))
                    for c in np.unique(label) if c])


def one_hot(labels):
    return torch.nn.functional.one_hot(labels.long(), 20).permute(2, 0, 1)[None].float()


def test_oracle_recovers_real_training_labels(tmp_path):
    """A perfect network, trained on labels from the real training transforms, scored at native size."""
    Image.fromarray(slice_label()).save(tmp_path / "s.png")
    dataset = Spider_dataset.__new__(Spider_dataset)  # only image_transform is needed (no tokenizer)
    dataset.label_mode = "nearest"
    dataset.mode = "train"
    steps = dataset.image_transform([224, 224]).transforms
    resize = Compose([t for t in steps if not isinstance(t, Randomizable)])
    trained = resize({k: str(tmp_path / "s.png") for k in ("image", "lf", "hf", "label")})["label"][0].as_tensor()
    label = slice_label().T  # PILReader layout

    def score(target, **options):
        prob = one_hot(target)
        return mean_dice(predict_native(prob, None, label.shape, InferenceOptions(**options)), label)

    exact = torch.nn.functional.interpolate(torch.tensor(label)[None, None].float(), (224, 224),
                                            mode="nearest-exact")[0, 0]
    before = score(trained)
    legacy = score(trained, upsample="logits", label_grid="legacy")
    assert legacy > before + 0.03 and legacy > 0.95
    assert legacy > score(trained, upsample="logits", label_grid="exact") + 0.03
    matched = score(exact, upsample="logits", label_grid="exact")
    assert abs(matched - legacy) < 0.01  # the legacy shift is fully undone
    assert matched > score(exact, upsample="logits", label_grid="legacy") + 0.03


@pytest.mark.parametrize("grid", ["legacy", "exact"])
@pytest.mark.parametrize("native", [448, 672, 641, 224, 130])
def test_grid_maps_sampled_pixels_to_their_network_pixel(grid, native):
    line = torch.arange(native).float()[None, None]
    mode = {"legacy": "nearest", "exact": "nearest-exact"}[grid]
    source = torch.nn.functional.interpolate(line, 224, mode=mode)[0, 0].long().numpy()
    error = native_to_network(native, 224, grid)[source] - np.arange(224)
    assert abs(error.mean()) < 1e-6
    assert np.abs(error).max() <= 1.0


def test_ensemble_uses_text_guided_branch2(tmp_path):
    generator = torch.Generator().manual_seed(1)
    a, b = torch.randn(1, 20, 16, 16, generator=generator), torch.randn(1, 20, 16, 16, generator=generator)
    label = torch.zeros(1, 1, 16, 16)
    run(TwoBranchNet(a, b), label, 16, str(tmp_path), ensemble=0.3)
    expected = (0.7 * a.softmax(1) + 0.3 * b.softmax(1)).argmax(1)[0].numpy()
    saved = np.asarray(Image.open(tmp_path / "1_t2_0_5_pred.png"))
    np.testing.assert_array_equal(np.flipud(saved).T, expected)


def test_postprocess_relabels_only_small_components():
    volume = np.zeros((5, 60, 60), np.uint8)
    volume[:, 5:25, 5:25] = 1      # body, 2000 voxels
    volume[1:4, 10:16, 40:45] = 1  # posterior element, 90 voxels (4.5%): kept
    volume[:, 30:50, 5:25] = 2
    volume[2, 38:41, 10:13] = 1    # wrong-level patch inside vertebra 2
    volume[2, 55:57, 55:57] = 1    # speck in the background
    volume[2, 25, 25] = 1          # touches the body only diagonally: 26-connected, kept
    cleaned, removed = remove_small_components(volume, 0.02, spacing=(4.0, 0.5, 0.5))
    expected = volume.copy()
    expected[2, 38:41, 10:13] = 2
    expected[2, 55:57, 55:57] = 0
    np.testing.assert_array_equal(cleaned, expected)
    assert removed == 13
    unchanged, removed = remove_small_components(expected)
    assert removed == 0 and unchanged is expected


@pytest.fixture
def small_dataset(tmp_path, monkeypatch):
    """One 4-slice SPIDER-like case with every file Spider_dataset reads."""
    from transformers import BertTokenizerFast, PreTrainedTokenizerBase

    if not hasattr(PreTrainedTokenizerBase, "encode_plus"):  # removed in transformers 5
        monkeypatch.setattr(PreTrainedTokenizerBase, "encode_plus", PreTrainedTokenizerBase.__call__, raising=False)

    volume = np.stack([np.roll(slice_label()[::5, ::5], s, axis=1) for s in range(4)])
    root = tmp_path / "png" / "valid"
    for sub in ("image", "label", "low_frequency", "high_frequency", "text"):
        (root / sub).mkdir(parents=True)
        for s in range(4):
            if sub != "text":
                Image.fromarray(volume[s]).save(root / sub / f"1_t2_{s}_4.png")
            else:
                (root / sub / f"1_t2_{s}_4.txt").write_text("a spine")
    (tmp_path / "mha" / "valid" / "label").mkdir(parents=True)
    sitk.WriteImage(sitk.GetImageFromArray(volume), str(tmp_path / "mha/valid/label/1_t2.mha"))
    (tmp_path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "spine"]))
    BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt")).save_pretrained(tmp_path / "bert")
    return SimpleNamespace(root_path=str(tmp_path / "png"), image_size=32, num_classes=20,
                           bert_type=str(tmp_path / "bert"), text_length=8, output_dir=str(tmp_path)), volume


class RandomNet(torch.nn.Module):
    """Deterministic, input-dependent two-branch network."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv1, self.conv2 = torch.nn.Conv2d(2, 20, 5, padding=2), torch.nn.Conv2d(2, 20, 5, padding=2)

    def forward(self, data, step=1, training=True):
        out = self.conv2(data) if step == 2 else self.conv1(data[0])
        return -out, out


def test_compare_script_matches_test_slice_and_evaluator(small_dataset, tmp_path):
    args, _ = small_dataset
    spec = importlib.util.spec_from_file_location(
        "compare_inference", Path(__file__).resolve().parents[1] / "scripts" / "compare_inference.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    net = RandomNet()
    reports = script.compare(args, net, "valid")
    assert len(reports) == 8 and "logits+ens0.5+post" in script.format_table(reports)

    args.eval_upsample, args.eval_ensemble, args.eval_postprocess = "logits", 0.3, True
    folder = tmp_path / "pred"
    folder.mkdir()
    for batch in eval_loader(args, "valid"):
        run_slice(batch["image"], batch["lf"], batch["hf"], batch["label"], batch["text"], net, 20,
                  patch_size=[32, 32], test_save_path=str(folder), case=batch["file_name"][0],
                  compute_metrics=False, options=InferenceOptions.from_config(args))
    evaluator = evaluator_from_config(args, "valid")
    report = evaluator.evaluate(folder, folder / "volumes", log=lambda _: None)
    assert report["postprocess"]["enabled"] and report["postprocess"]["min_fraction"] == 0.02
    assert report["mean"] == reports["logits+ens0.3+post"]["mean"]
    assert report["cases"] == reports["logits+ens0.3+post"]["cases"]
    saved = json.loads((folder / "volumes" / "metrics_3d.json").read_text())
    assert saved["postprocess"] == report["postprocess"]
    assert reports["legacy"]["mean"] != reports["logits"]["mean"]
    assert reports["legacy"]["postprocess"] == {"enabled": False}


def test_postprocess_default_is_off(small_dataset):
    args, _ = small_dataset
    assert evaluator_from_config(args, "valid").postprocess is False
    with pytest.raises(ValueError):
        VolumeEvaluator("unused", postprocess_min_fraction=2)

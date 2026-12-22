"""Architecture options of the CPS network, on CPU with small random weights.

The left branch needs ``mamba_ssm``; any importable implementation works (a CPU
reference of the selective scan is enough). Without it only the APGM tests run.
"""
import pytest
import torch
from transformers import BertConfig, BertModel, ConvNextConfig, ConvNextModel

from model.fusion import APGM

DIM, TOKENS, CLASSES = 768, 12, 20


def make_apgm(text_fusion):
    torch.manual_seed(0)
    return APGM(DIM, TOKENS, TOKENS, text_fusion=text_fusion).eval()


@torch.no_grad()
def run_apgm(apgm, pad_seed, gamma=1.0):
    """Only the embeddings at PAD positions depend on ``pad_seed``."""
    apgm.gamma.fill_(gamma)
    fixed = torch.Generator().manual_seed(1)
    visual = torch.randn(2, 16, DIM, generator=fixed)
    texts = [torch.randn(2, TOKENS, DIM, generator=fixed) for _ in range(2)]
    masks = [(torch.arange(TOKENS) < n).long().expand(2, -1) for n in (4, 7)]
    pad = torch.Generator().manual_seed(pad_seed)
    texts = [torch.where(m.bool().unsqueeze(-1), t, torch.randn(t.shape, generator=pad))
             for t, m in zip(texts, masks)]
    return apgm(visual, *texts, mask=masks[0], mask2=masks[1])


def test_masked_fusion_ignores_pad_embeddings():
    legacy, masked = make_apgm("legacy"), make_apgm("masked")
    assert not torch.allclose(run_apgm(legacy, 1), run_apgm(legacy, 2), atol=1e-2)
    assert torch.equal(run_apgm(masked, 1), run_apgm(masked, 2))


def test_masked_fusion_bounds_the_second_text_feature():
    masked = make_apgm("masked")
    residual = run_apgm(masked, 1, gamma=1.0) - run_apgm(masked, 1, gamma=0.0)
    assert residual.pow(2).mean().sqrt() == pytest.approx(1.0, abs=0.05)


def test_fusion_modes_share_checkpoints_and_reject_unknown_names():
    make_apgm("masked").load_state_dict(make_apgm("legacy").state_dict(), strict=True)
    with pytest.raises(ValueError, match="text_fusion"):
        make_apgm("other")


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    pytest.importorskip("mamba_ssm")
    import model.SwinUMambaD_text_cross as swin
    from model.model_ftp import CPS

    root = tmp_path_factory.mktemp("pretrained")
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=30, hidden_size=DIM, num_hidden_layers=2, num_attention_heads=4,
                         intermediate_size=64)).save_pretrained(root / "bert")
    ConvNextModel(ConvNextConfig(depths=[1, 1, 1, 1])).save_pretrained(root / "convnext")

    def _build(**options):
        torch.manual_seed(0)
        return CPS(2, CLASSES, bert_type=str(root / "bert"), txt_emb=torch.randn(CLASSES, DIM),
                   text_length=TOKENS, vision_type=str(root / "convnext"), **options)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(swin, "load_pretrained_ckpt", lambda model, **_: model)
        yield _build


def left_input(height, width, batch=1):
    text = {"input_ids": torch.arange(5, 5 + TOKENS).repeat(batch, 1),
            "attention_mask": (torch.arange(TOKENS) < 6).long().repeat(batch, 1)}
    image = torch.randn(batch, 2, height, width, generator=torch.Generator().manual_seed(2))
    return [image, text, text]


def test_any_multiple_of_32_and_clear_error_otherwise(build):
    model = build(hires_head=True).eval()
    with torch.no_grad():
        for output in (*model(left_input(64, 96), step=1), *model(left_input(64, 96)[0], step=2)):
            assert output.shape == (1, CLASSES, 64, 96)
    for data, step in ((left_input(64, 80), 1), (left_input(64, 80)[0], 2)):
        with pytest.raises(ValueError, match="multiple of 32"):
            model(data, step=step)


def test_frozen_text_encoder_stays_in_eval_mode(build):
    text = left_input(32, 32)[1]
    for frozen in (False, True):
        encoder = build(freeze_text_eval=frozen).train().branch1.text_encoder
        assert encoder.project_head.training
        first, second = (encoder(**text)["feature"][-1] for _ in range(2))
        assert torch.equal(first, second) == frozen


def test_hires_head_is_neutral_at_init_and_trains(build):
    base, model = build(), build(hires_head=True)
    head = model.branch1.decoder.hires_head
    assert sum(p.numel() for p in head.parameters()) < 300_000
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(".hires_head." in name for name in missing)
    assert not any("hires_head" in name for name in base.state_dict())
    for name, value in build(hires_head=True).state_dict().items():
        if ".hires_head." not in name:
            assert torch.equal(value, base.state_dict()[name]), name  # same seed, same weights
    data = left_input(32, 32)
    with torch.no_grad():
        for expected, output in zip(base.eval()(data), model.eval()(data)):
            assert torch.equal(expected, output)

    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
    target = torch.randint(0, CLASSES, (1, 32, 32), generator=torch.Generator().manual_seed(3))
    for _ in range(2):  # the zero-initialised layer blocks the others in step 1
        optimizer.zero_grad()
        sum(torch.nn.functional.cross_entropy(o, target) for o in model(data)).backward()
        optimizer.step()
    assert all(p.grad.abs().sum() > 0 for p in head.parameters())


def test_build_model_forwards_config_keys(build, tmp_path, monkeypatch):
    import model.model_ftp as model_ftp
    from config import CfgNode
    from utils.runtime import build_model

    class FakeCPS:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def cuda(self):
            return self

    monkeypatch.setattr(model_ftp, "CPS", FakeCPS)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    torch.save(torch.zeros(1), tmp_path / "text.pth")
    base = dict(in_chans=2, num_classes=CLASSES, bert_type="", vision_type="", text_length=TOKENS,
                text_emb_path=str(tmp_path / "text.pth"))
    keys = ("text_fusion", "freeze_text_eval", "hires_head")
    for options, expected in (({}, ("legacy", False, False)),
                              (dict(zip(keys, ("masked", True, True))), ("masked", True, True))):
        kwargs = build_model(CfgNode({**base, **options})).kwargs
        assert tuple(kwargs[k] for k in keys) == expected

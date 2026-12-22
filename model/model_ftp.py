from monai.networks.nets import SwinUNETR
from model.SwinUMambaD_text_cross import HighResHead, get_swin_umamba_d_from_plans as SwinUMambaD_text
from model.convnext_pixel import ConvNeXt
import torch.nn as nn
import torch


class CPS(nn.Module):

    def __init__(self, in_chans, num_classes, bert_type=None, txt_emb=None, text_length=None, vision_type=None,
                 text_fusion="legacy", freeze_text_eval=False, hires_head=False):
        super(CPS, self).__init__()
        self.branch1 = SwinUMambaD_text(
            num_input_channels=in_chans,
            num_classes=num_classes,
            bert_type=bert_type,
            text_length=text_length,
            text_fusion=text_fusion,
            freeze_text_eval=freeze_text_eval,
        )
        self.branch2 = ConvNeXt(
            vision_type=vision_type,
            project_dim=768,
            num_classes=num_classes,
            txt_emb=txt_emb
        )
        if hires_head:
            # Built last: all other weights keep the same seeded initialisation,
            # and InitWeights_He in branch1 cannot overwrite the zero-init layer.
            decoder = self.branch1.decoder
            decoder.hires_head = HighResHead(in_chans, decoder.seg_layers[-1].in_channels, num_classes)

    def forward(self, data, step=1, training=True):
        height, width = (data if torch.is_tensor(data) else data[0]).shape[-2:]
        if height % 32 or width % 32:
            raise ValueError(f"image_size must be a multiple of 32, got {height}x{width}")
        if not training:
            pred1 = self.branch1(data)
            return pred1

        if step == 1:
            return self.branch1(data)
        elif step == 2:
            return self.branch2(data)

from monai.networks.nets import SwinUNETR
from model.SwinUMambaD_text_cross import get_swin_umamba_d_from_plans as SwinUMambaD_text
from model.convnext_pixel import ConvNeXt
import torch.nn as nn
import torch


class CPS(nn.Module):

    def __init__(self, in_chans, num_classes, bert_type=None, txt_emb=None, text_length=None, vision_type=None):
        super(CPS, self).__init__()
        self.branch1 = SwinUMambaD_text(
            num_input_channels=in_chans,
            num_classes=num_classes,
            bert_type=bert_type,
            text_length=text_length
        )
        self.branch2 = ConvNeXt(
            vision_type=vision_type,
            project_dim=768,
            num_classes=num_classes,
            txt_emb=txt_emb
        )


    def forward(self, data, step=1, training=True):
        if not training:
            pred1 = self.branch1(data)
            return pred1

        if step == 1:
            return self.branch1(data)
        elif step == 2:
            return self.branch2(data)

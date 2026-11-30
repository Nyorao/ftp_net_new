import torch
import torch.nn as nn
from einops import rearrange, repeat
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.upsample import SubpixelUpsample
from transformers import AutoTokenizer, AutoModel
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock


class VisionModel(nn.Module):

    def __init__(self, vision_type, project_dim):
        super(VisionModel, self).__init__()

        self.model = AutoModel.from_pretrained(vision_type, output_hidden_states=True)
        self.project_head = nn.Linear(768, project_dim)
        self.spatial_dim = 768

    def forward(self, x):
        output = self.model(x, output_hidden_states=True)
        embeds = output['pooler_output'].squeeze()
        project = self.project_head(embeds)

        return {"feature": output['hidden_states'], "project": project}


class Conv_BN_Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, activation='leakyrelu'):
        super(Conv_BN_Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        if activation == "leakyrelu":
            self.activation = nn.LeakyReLU()
        elif activation == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif activation == "gelu":
            self.activation = nn.GELU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x


class MLP_Block(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, activation='gelu'):
        super().__init__()
        self.l1 = nn.Linear(in_channels, hidden_channels)
        self.l2 = nn.Linear(hidden_channels, out_channels)
        if activation == 'gelu':
            self.activation = nn.GELU()
        else:
            self.activation = nn.Identity()

    def forward(self, x):
        x = self.l1(x)
        x = self.activation(x)
        x = self.l2(x)
        return x


class ConvNeXt(nn.Module):

    def __init__(self, vision_type, project_dim, num_classes, txt_emb=None):

        super(ConvNeXt, self).__init__()

        self.encoder = VisionModel(vision_type, project_dim)

        self.spatial_dim = [7, 14, 28, 56]  # 224*224
        feature_dim = [768, 384, 192, 96]

        self.decoder16 = UnetrUpBlock(
            spatial_dims=2,
            in_channels=feature_dim[0],
            out_channels=feature_dim[1],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name="instance",
            res_block=True,
        )

        self.decoder8 = UnetrUpBlock(
            spatial_dims=2,
            in_channels=feature_dim[1],
            out_channels=feature_dim[2],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name="instance",
            res_block=True,
        )

        self.decoder4 = UnetrUpBlock(
            spatial_dims=2,
            in_channels=feature_dim[2],
            out_channels=feature_dim[3],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name="instance",
            res_block=True,
        )

        self.decoder1 = SubpixelUpsample(2, feature_dim[3], 48, 4)
        self.out = UnetOutBlock(2, in_channels=48, out_channels=num_classes)

        self.txt2vis = nn.Linear(512, 768)
        self.en_fea_conv = Conv_BN_Block(768, 192)
        self.fusion_mlp = MLP_Block(192, 48, 20)
        self.fusion_conv = Conv_BN_Block(1536, 768)
        self.txt_emb = txt_emb

    def forward_up_features(self, x_downsample):
        os32 = x_downsample[3]
        os16 = self.decoder16(os32, x_downsample[2])
        os8 = self.decoder8(os16, x_downsample[1])
        os4 = self.decoder4(os8, x_downsample[0])
        os1 = self.decoder1(os4)

        out = self.out(os1)
        return out

    def forward(self, image):

        if image.shape[1] == 1:
            image = repeat(image, 'b 1 h w -> b c h w', c=3)

        if image.shape[1] == 2:
            c1 = image[:, 0:1, :, :]  # 取第一个通道，shape = [B,1,H,W]
            c2 = image[:, 1:2, :, :]  # 取第二个通道，shape = [B,1,H,W]
            image = torch.cat([c1, c1, c2], dim=1)  # 拼接 -> [B,3,H,W]

        image_output = self.encoder(image)
        image_features, image_project = image_output['feature'], image_output['project']

        if len(image_features[0].shape) == 4:
            image_features = image_features[1:]  # 4 8 16 32   convnext: Embedding + 4 layers feature map

        pixel_features = image_features
        pixel_features = list(pixel_features)
        out = self.forward_up_features(image_features)

        # pixel
        pixel_features[3] = self.psgm(pixel_features[3])
        out_pixel = self.forward_up_features(pixel_features)

        return out, out_pixel


    def psgm(self, x):
        # B H W C -> B C H W
        # x = x.permute(0, 3, 1, 2)
        # last layer fea : B * 768 * 7 * 7
        bs, _, h, w = x.shape

        # convert img fea B * 768 * 7 * 7 -> B * 192 * 7 * 7
        img_fea = self.en_fea_conv(x)
        # convert txt_emb 20*512->20*768
        txt_emb = self.txt_emb
        # reshape txt_emb-> B * 768 * 7 * 7 * 20
        txt_emb = txt_emb.unsqueeze(2).unsqueeze(2).unsqueeze(0).repeat(bs, 1, 1, h, w).permute(0, 2, 3, 4, 1)

        # compute fusion weight
        fusion_weight = img_fea.view(bs, 192, h * w).permute(0, 2, 1)
        # B * 1 * 7 * 7 * 20
        fusion_weight = self.fusion_mlp(fusion_weight).view(bs, h, w, -1).unsqueeze(1).softmax(-1)

        # B * 256 * 7 * 7
        txt_emb = (txt_emb * fusion_weight).sum(-1)

        x = self.fusion_conv(torch.cat((x, txt_emb), dim=1))

        # B C H W -> B H W C
        # x = x.permute(0, 2, 3, 1)
        return x


import torch
import torch.nn as nn
from einops import rearrange, repeat
import math
import torch.nn.functional as F
from monai.networks.blocks.unetr_block import UnetrUpBlock


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout=0, max_len: int = 5000) -> None:
        super(PositionalEncoding, self).__init__()

        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # size=(1, L, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        #  output = word_embedding + positional_embedding
        x = x + nn.Parameter(
            self.pe[:, : x.size(1)], requires_grad=False
        )  # size = [batch, L, d_model]
        return self.dropout(x)  # size = [batch, L, d_model]


class SelfAugment(nn.Module):
    def __init__(self, in_channels):
        super(SelfAugment, self).__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.vis_pos = PositionalEncoding(in_channels)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=in_channels, num_heads=1, batch_first=True
        )
        self.self_attn_norm = nn.LayerNorm(in_channels)

    def forward(self, x):
        vis = self.norm(x)
        q = k = self.vis_pos(vis)
        vis = self.self_attn(q, k, value=vis)[0]
        vis = self.self_attn_norm(vis)
        vis = x + vis
        return vis


class FeedLinear(nn.Module):
    def __init__(self, d_model, d_ff):
        super(FeedLinear, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.linear1(x))
        x = self.linear2(x)
        return x


class APGM(nn.Module):
    def __init__(
        self,
        in_channels: int,
        output_text_len: int,
        input_text_len: int = None,
        embed_dim: int = 768,
        text_fusion: str = "legacy",
    ):
        """``text_fusion="masked"`` keeps [PAD] tokens out of the token-mixing
        ``text_project`` and of the affinity terms, and uses the normalised
        second-text feature. Both modes have the same parameters."""
        super(APGM, self).__init__()
        if text_fusion not in ("legacy", "masked"):
            raise ValueError(f"text_fusion must be 'legacy' or 'masked', got {text_fusion!r}")
        self.masked = text_fusion == "masked"
        self.in_channels = in_channels
        self.augment = SelfAugment(in_channels)
        self.cross_attn_norm = nn.LayerNorm(in_channels)
        self.cross_attn1 = nn.MultiheadAttention(
            embed_dim=in_channels, num_heads=4, batch_first=True
        )
        self.cross_attn2 = nn.MultiheadAttention(
            embed_dim=in_channels, num_heads=4, batch_first=True
        )
        self.text_project = nn.Sequential(
            nn.Conv1d(input_text_len, output_text_len, kernel_size=1, stride=1),
            nn.GELU(),
            nn.Linear(embed_dim, in_channels),
            nn.LeakyReLU(),
        )
        self.vis_pos = PositionalEncoding(in_channels)
        self.txt_pos = PositionalEncoding(in_channels, max_len=output_text_len)
        self.norm1 = nn.LayerNorm(in_channels)
        self.norm2 = nn.LayerNorm(in_channels)
        self.norm3 = nn.LayerNorm(in_channels)
        self.norm4 = nn.LayerNorm(in_channels)
        self.norm5 = nn.LayerNorm(in_channels)
        self.scale = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        self.fl1 = FeedLinear(in_channels, in_channels * 2)
        self.fl2 = FeedLinear(in_channels, in_channels * 2)
        self.line = nn.Linear(output_text_len, in_channels)

        self.text_project2 = nn.Sequential(
            nn.Conv1d(input_text_len, output_text_len, kernel_size=1, stride=1),
            nn.GELU(),
            nn.Linear(embed_dim, in_channels),
            nn.LeakyReLU(),
        )
        self.cross_attn_norm2 = nn.LayerNorm(in_channels)
        self.cross_attn3 = nn.MultiheadAttention(
            embed_dim=in_channels, num_heads=4, batch_first=True
        )
        self.cross_attn4 = nn.MultiheadAttention(
            embed_dim=in_channels, num_heads=4, batch_first=True
        )
        self.norm6 = nn.LayerNorm(in_channels)
        self.norm7 = nn.LayerNorm(in_channels)
        self.norm8 = nn.LayerNorm(in_channels)
        self.norm9 = nn.LayerNorm(in_channels)
        self.norm10 = nn.LayerNorm(in_channels)
        self.scale2 = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        self.fl3 = FeedLinear(in_channels, in_channels * 2)
        self.fl4 = FeedLinear(in_channels, in_channels * 2)
        self.line2 = nn.Linear(output_text_len, in_channels)
        
        self.gamma = nn.Parameter(torch.zeros(1))

        self.gate = nn.Sequential(
            nn.Conv1d(in_channels * 2, in_channels, kernel_size=1), nn.Sigmoid()
        )

    def _drop_pad(self, tokens, pad_mask):
        """Zero the padded text positions of [B, L, C] (``masked`` mode only)."""
        if not self.masked or pad_mask is None:
            return tokens
        return tokens.masked_fill(pad_mask.unsqueeze(-1), 0)

    def forward(self, x, txt, txt2, mask=None, mask2=None):
        """
        x:[B N C1]
        tExt:[B,L,C]
        t2:[B,L,C]

        x: [B, N, C1] 视觉特征
        txt: [B, L, C_emb] 第一个文本特征
        txt2: [B, L, C_emb] 第二个文本特征
        mask: [B, L] 第一个文本的注意力掩码 (1为真实, 0为PAD)
        mask2: [B, L] 第二个文本的注意力掩码 (1为真实, 0为PAD)
        """
        pad_mask1 = (mask == 0) if mask is not None else None
        pad_mask2 = (mask2 == 0) if mask2 is not None else None

        # text_project 的 Conv1d 在 token 维上混合，PAD 必须在它之前清零
        txt = self.text_project(self._drop_pad(txt, pad_mask1))
        txt2 = self.text_project2(self._drop_pad(txt2, pad_mask2))

        # 第一个文本分支
        vis = self.augment(x)

        vis2 = self.norm1(vis)

        # 图像 Query 文本：文本是 Key/Value，所以要遮蔽文本的 Padding
        vis2_v, _ = self.cross_attn1(
            query=self.vis_pos(vis2),
            key=self.txt_pos(txt),
            value=txt,
            key_padding_mask=pad_mask1,
        )

        # 文本 Query 图像：图像是 Key/Value，图像没有 Padding，这里不需要传 mask
        vis2_l, _ = self.cross_attn2(
            query=self.txt_pos(txt), key=self.vis_pos(vis2), value=vis2
        )
        vis2_v = self.norm2(vis2_v + vis2)
        vis2_l = self.norm3(vis2_l + txt)
        vis2_v = self.norm4(self.fl1(vis2_v) + vis2_v)
        vis2_l = self.norm5(self.fl2(vis2_l) + vis2_l)
        vis2_l = self._drop_pad(vis2_l, pad_mask1)
        vis2 = vis2_v + self.line(torch.matmul(vis2_v, vis2_l.transpose(1, 2)))
        vis2 = self.cross_attn_norm(vis2)


        # vis = vis*self.scale*vis2

        # 新文本分支
        # 图像 Query 文本2：遮蔽文本2的 Padding
        vis3 = self.norm1(vis)
        vis3_v, _ = self.cross_attn3(
            query=self.vis_pos(vis3),
            key=self.txt_pos(txt2),
            value=txt2,
            key_padding_mask=pad_mask2,
        )
        # 文本2 Query 图像
        vis3_l, _ = self.cross_attn4(
            query=self.txt_pos(txt2), key=self.vis_pos(vis3), value=vis3
        )

        vis3_v = self.norm6(vis3_v + vis2)
        vis3_l = self.norm7(vis3_l + txt2)
        vis3_v = self.norm8(self.fl3(vis3_v) + vis3_v)
        vis3_l = self.norm9(self.fl4(vis3_l) + vis3_l)
        vis3_l = self._drop_pad(vis3_l, pad_mask2)
        vis3_fused = vis3_v + self.line2(torch.matmul(vis3_v, vis3_l.transpose(1, 2)))
        if self.masked:
            # 随机初始化下，未归一化时其 RMS 约为 vis2 的 15 倍
            vis3_fused = self.cross_attn_norm2(vis3_fused)

        # 【核心修改】：零初始化残差连接
        # 在训练刚开始时，gamma=0，此时 output 完全等于 vis_base
        # 随着训练进行，模型会学习如何利用 vis3_fused 来优化结果
        output = vis2 + self.gamma * vis3_fused
        return output

import os.path

import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom
import torch.nn as nn
import SimpleITK as sitk
from tqdm import tqdm
from torch.nn import functional as F
from torchvision import transforms
from PIL import Image
import matplotlib as plt

class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        # print('inputshape', inputs.shape)  [24, 20, 224, 224]
        if softmax:
            # print('张量最小值：', inputs.min(), '张量最大值：', inputs.max())
            inputs = torch.softmax(inputs, dim=1)
            # print('张量最小值：', inputs.min(), '张量最大值：', inputs.max())
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(),
                                                                                                  target.size())
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    elif gt.sum() == 0:
        return np.nan, np.nan
    else:
        return 0, np.nan

def test_slice(image, lf_batch, hf_batch, label, text, net, classes, patch_size=[224, 224], test_save_path=None, case=None, z_spacing=1, return_counts=False, compute_metrics=True):
    label = label.squeeze(0).squeeze(0).cpu().detach().numpy()
    
    text['input_ids'] = text['input_ids'].cuda()
    text['attention_mask'] = text['attention_mask'].cuda()

    #第二个文本输入
    text['input_ids2']=text['input_ids2'].cuda()
    text['attention_mask2'] = text['attention_mask2'].cuda()

    t1 = {
        'input_ids': text['input_ids'], 
        'attention_mask': text['attention_mask']
    }
    t2 = {
        'input_ids': text['input_ids2'], 
        'attention_mask': text['attention_mask2']
    }

    input = [torch.cat([image, lf_batch], dim=1), t1,t2]
    # print(f'image shape{image.shape} label shape{label.shape}')
    net.eval()
    x, y = label.shape[0], label.shape[1]
    with torch.no_grad():
        _, out = net(input, training=False)
        out = torch.argmax(torch.softmax(out, dim=1), dim=1).squeeze(0)
        out = out.cpu().detach().numpy()
        if x != patch_size[0] or y != patch_size[1]:
            prediction = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
        else:
            prediction = out
    metric_list = []
    if compute_metrics:  # 2D per-slice metrics; skipped when only the 3D volumes are scored
        for i in range(1, classes):
            metric_list.append(calculate_metric_percase(prediction == i, label == i))
    if test_save_path is not None:
        output_image = Image.fromarray(np.transpose(prediction.astype(np.uint8), (1, 0)))
        output_image = output_image.transpose(Image.FLIP_TOP_BOTTOM)
        output_image.save(os.path.join(test_save_path, case.split('.')[0] + "_pred.png"))
    if return_counts:
        counts = np.array([[np.count_nonzero((prediction == c) & (label == c)) for c in range(classes)],
                           [np.count_nonzero(label == c) for c in range(classes)],
                           [np.count_nonzero(prediction == c) for c in range(classes)]], dtype=np.int64)
        return metric_list, counts
    return metric_list

def hf_weighted_ce_loss(pred, target, hf_image, alpha=0.3):
    """
    基于高频图像先验的加权交叉熵损失
    hf_image 来自原图 DWT 高频子带
    """
    # 1. 基础交叉熵 [B, H, W]
    ce_loss = F.cross_entropy(pred, target, reduction='none')

    # 2. 尺寸对齐
    if hf_image.shape[-2:] != ce_loss.shape[-2:]:
        hf_image = F.interpolate(hf_image, size=ce_loss.shape[-2:], mode='bilinear')
    hf_squeeze = hf_image.squeeze(1)  # [B, H, W]

    # 3. 归一化
    flat = hf_squeeze.reshape(-1)
    # 截断最低 2% 和最高 98% 的值，滤除噪声和极端亮点
    low = torch.quantile(flat, 0.02)
    high = torch.quantile(flat, 0.98)
    hf_norm = (hf_squeeze - low) / (high - low + 1e-8)
    hf_norm = torch.clamp(hf_norm, 0, 1)   # 强制限制在 [0, 1]

    # 4. 压缩高权重：开方或平方根，让强纹理的惩罚不那么尖锐
    #    同时保留边缘的相对对比度
    hf_compressed = hf_norm.pow(0.5)      # 用 sqrt 压缩，1 -> 1, 0.5 -> 0.7

    # 5. 构建权重掩码：背景 = 1，最亮边缘 = 1+alpha
    weight_map = 1.0 + alpha * hf_compressed

    # 6. 加权平均
    weighted_loss = torch.mean(ce_loss * weight_map)
    return weighted_loss

class TDFRLoss(nn.Module):
    def __init__(self):
        super(TDFRLoss, self).__init__()
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
        self.register_buffer('weight_x', sobel_x)
        self.register_buffer('weight_y', sobel_y)

    def forward(self, pred, hf_image):
        """
        pred: [B, C, H, W] Branch 1的预测 logits
        hf_image: [B, 1, H, W] 真实的高频图像
        """
        # 1. 提取预测图的概率分布
        prob = torch.softmax(pred, dim=1)
        
        # 重点约束前景类别 (
        foreground_prob = torch.sum(prob[:, 1:, :, :], dim=1, keepdim=True)
        
        # 2. 计算预测前景图的空间梯度
        grad_x = F.conv2d(foreground_prob, self.weight_x, padding=1)
        grad_y = F.conv2d(foreground_prob, self.weight_y, padding=1)
        pred_edges = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        
        # 3. 归一化预测边缘和真实 HF 图像，使其在统一尺度对比
        pred_edges = pred_edges / (pred_edges.max() + 1e-8)
        hf_norm = hf_image / (hf_image.max() + 1e-8)
        
        # 4. 计算 MSE 差异
        loss = F.mse_loss(pred_edges, hf_norm)
        
        return loss
def get_boundary_and_interior_masks(pseudo_label, num_classes=20, kernel_size=5):
    """
    根据伪标签动态生成边界掩码和内部核心掩码
    pseudo_label: [B, H, W] 伪标签 (如 max_r_pixel)
    """
    # 1. 转换为 One-hot 编码 [B, C, H, W]
    one_hot = F.one_hot(pseudo_label, num_classes).permute(0, 3, 1, 2).float()
    
    # 2. 膨胀 (Dilation) - 扩大目标
    dilation = F.max_pool2d(one_hot, kernel_size, stride=1, padding=kernel_size//2)
    
    # 3. 腐蚀 (Erosion) - 缩小目标 (通过对负值求最大池化实现)
    erosion = -F.max_pool2d(-one_hot, kernel_size, stride=1, padding=kernel_size//2)
    
    # 4. 边界 = 膨胀 - 腐蚀
    boundary = dilation - erosion
    # 将多通道的边界合并为一个全局边界掩码 [B, H, W]
    boundary_mask = (boundary.sum(dim=1) > 0).float()
    
    # 5. 内部核心区域 = 腐蚀后的结果 (排除掉边缘的模糊地带)
    interior_mask = (erosion.sum(dim=1) > 0).float()
    
    return boundary_mask, interior_mask

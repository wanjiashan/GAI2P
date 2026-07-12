import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange
from model.transformer.position_encoding import PositionEmbeddingCoordsSine
from model.transformer.transformer import LocalFeatureTransformer

class GAI2PNet(nn.Module):
    """
    基于GAI2P的改进网络，用于图像和点云之间的特征学习和对应关系学习
    """
    def __init__(self, opt):
        super(GAI2PNet, self).__init__()
        self.opt = opt
        
        # 点云编码器
        self.pc_encoder = PCEncoder(opt)
        
        # 图像编码器
        self.img_encoder = ImageEncoder()
        
        # 特征提取层
        self.pc_feature_layer = nn.Sequential(
            nn.Linear(2048, 1024, bias=False),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Linear(1024, 512, bias=False),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 128, bias=False)
        )
        
        # 图像特征层
        self.img_feature_layer = nn.Sequential(
            nn.Conv2d(128, 128, 1, bias=False),
            nn.InstanceNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 1, bias=False),
            nn.InstanceNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 1, bias=False)
        )
        
        # 位置编码
        self.img_pos_encoding = PositionEmbeddingCoordsSine(2, 128)
        self.pc_pos_encoding = PositionEmbeddingCoordsSine(3, 128)
        
        # Transformer
        self.transformer = LocalFeatureTransformer(D_MODEL=128, NHEAD=4, LAYER_NAMES=['self', 'cross'] * 4, ATTENTION='full')
        
        # 得分层
        self.pc_score_layer = nn.Sequential(
            nn.Conv1d(128, 128, 1, bias=False),
            nn.InstanceNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 64, 1, bias=False),
            nn.InstanceNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 1, 1, bias=False),
            nn.Sigmoid()
        )
        
        self.img_score_layer = nn.Sequential(
            nn.Conv2d(128, 128, 1, bias=False),
            nn.InstanceNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 64, 1, bias=False),
            nn.InstanceNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, pc_data_dict, img, fine_center_kpt_coors, fine_xy, fine_pc_inline_index, mode):
        """
        前向传播
        :param pc_data_dict: 点云数据字典
        :param img: 图像数据
        :param fine_center_kpt_coors: 精细关键点坐标
        :param fine_xy: 精细xy坐标
        :param fine_pc_inline_index: 精细点云内部索引
        :param mode: 模式('train'或'test')
        :return: 图像特征、点云特征、图像得分、点云得分等
        """
        # 点云编码
        pc_feature_set = self.pc_encoder(pc_data_dict)
        
        # 图像编码
        img_feature_set = self.img_encoder(img)
        
        # 提取特征
        pc_encode_feature = pc_feature_set[-1]  # [2560, 2048]
        pc_feature_middle = F.normalize(self.pc_feature_layer(pc_encode_feature), dim=1, p=2)  # [128, 2560]
        
        img_s8_feature_map = F.normalize(img_feature_set[-4], dim=1, p=2)  # [1, 128, 20, 64]
        img_feature = self.img_feature_layer(img_s8_feature_map)  # [1, 128, 20, 64]
        
        # 位置编码
        img_x, img_y = torch.meshgrid(torch.arange(0, self.opt.img_H//8), torch.arange(0, self.opt.img_W//8), indexing='ij')
        img_xy = rearrange(torch.cat((img_x.unsqueeze(-1), img_y.unsqueeze(-1)), dim=2).expand(1, self.opt.img_H//8, self.opt.img_W//8, 2), 'b h w d -> b (h w) d').cuda()
        img_pos = self.img_pos_encoding(img_xy)
        pc_pos = self.pc_pos_encoding(pc_data_dict['points'][-1].unsqueeze(0))
        
        # Transformer特征融合
        image_feature_8 = rearrange(img_feature, 'b c h w -> b (h w) c') + img_pos
        pc_feature_8 = pc_feature_middle.unsqueeze(0) + pc_pos
        image_feature_mid, pc_features_fusion = self.transformer(image_feature_8, pc_feature_8)
        
        image_feature_mid = rearrange(image_feature_mid, 'b (h w) c -> b c h w', h=img_s8_feature_map.shape[2])
        pc_features_fusion = rearrange(pc_features_fusion, 'b n c -> b c n')
        
        # 计算得分
        coarse_pc_score = self.pc_score_layer(pc_features_fusion)
        coarse_img_score = self.img_score_layer(image_feature_mid)
        
        # 特征归一化
        pc_feature_norm = F.normalize(torch.squeeze(pc_features_fusion), dim=0, p=2)
        img_feature_norm = F.normalize(image_feature_mid, dim=1, p=2)
        
        # 精细匹配
        if mode == 'train' or mode == 'val':
            fine_pc_inline_feature = pc_feature_set[-4][fine_pc_inline_index]  # [128, 64]
            fine_img_feature_patch = torch.squeeze(extract_patch(img_feature, fine_center_kpt_coors))  # [128, 128, 4, 4]
            fine_center_xy = None
            coarse_pc_points = None
        elif mode == 'test':
            coarse_xy, pc_inline_index = fine_process(coarse_pc_score, pc_feature_norm, img_feature_norm)
            coarse_pc_points = pc_data_dict['points'][-1][pc_inline_index]
            
            fine_center_xy = coarse_xy.cuda() * 4
            fine_img_feature_patch = torch.squeeze(extract_patch(img_feature, fine_center_xy))
            fine_pc_inline_feature = pc_feature_set[-4][torch.squeeze(pc_inline_index)]
        
        return img_feature_norm, pc_feature_norm, coarse_img_score, coarse_pc_score, fine_img_feature_patch, fine_pc_inline_feature, fine_center_xy, coarse_pc_points


class PCEncoder(nn.Module):
    """点云编码器"""
    def __init__(self, opt):
        super(PCEncoder, self).__init__()
        self.opt = opt
        
        # 点云特征提取网络
        self.point_net = nn.Sequential(
            nn.Conv1d(4, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Conv1d(512, 1024, 1, bias=False),
            nn.BatchNorm1d(1024),
            nn.ReLU()
        )
        
        # 全局特征提取
        self.global_feature = nn.Sequential(
            nn.Conv1d(1024, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Conv1d(512, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU()
        )
        
        # 多尺度特征提取
        self.multi_scale_features = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1024, 128, 1, bias=False),
                nn.BatchNorm1d(128),
                nn.ReLU()
            ),
            nn.Sequential(
                nn.Conv1d(1024, 128, 1, bias=False),
                nn.BatchNorm1d(128),
                nn.ReLU()
            ),
            nn.Sequential(
                nn.Conv1d(1024, 128, 1, bias=False),
                nn.BatchNorm1d(128),
                nn.ReLU()
            ),
            nn.Sequential(
                nn.Conv1d(1024, 128, 1, bias=False),
                nn.BatchNorm1d(128),
                nn.ReLU()
            )
        ])
    
    def forward(self, pc_data_dict):
        """
        点云编码
        :param pc_data_dict: 点云数据字典
        :return: 多尺度特征列表
        """
        # 提取点云特征
        points = pc_data_dict['points'][-1]  # [3, N]
        feats = pc_data_dict['feats']  # [N]
        
        # 确保特征维度匹配
        if feats.dim() == 1:
            feats = feats.unsqueeze(0)  # [1, N]
        
        # 转换维度以适应Conv1d
        points = points.transpose(0, 1)  # [N, 3]
        feats = feats.transpose(0, 1)  # [N, 1]
        
        # 确保两个张量的第一维相同
        if points.size(0) != feats.size(0):
            # 如果点数不同，选择较小的那个
            min_size = min(points.size(0), feats.size(0))
            points = points[:min_size]
            feats = feats[:min_size]
        
        x = torch.cat([points, feats], dim=1)  # [N, 4]
        x = x.transpose(0, 1).unsqueeze(0)  # [1, 4, N]
        
        # 提取特征
        point_features = self.point_net(x)  # [1, 1024, N]
        
        # 提取全局特征
        global_feat = torch.max(point_features, dim=2, keepdim=True)[0]  # [1, 1024, 1]
        global_feat = self.global_feature(global_feat)  # [1, 256, 1]
        
        # 提取多尺度特征
        multi_scale_feats = []
        for i, layer in enumerate(self.multi_scale_features):
            feat = layer(point_features)  # [1, 128, N]
            multi_scale_feats.append(feat.squeeze(0))  # [128, N]
        
        # 添加全局特征
        multi_scale_feats.append(global_feat.squeeze(0))  # [256, 1]
        
        return multi_scale_feats


class ImageEncoder(nn.Module):
    """图像编码器"""
    def __init__(self):
        super(ImageEncoder, self).__init__()
        
        # 使用ResNet作为基础网络
        self.resnet = ResNet(in_channels=3, block=BasicBlock, layers=[2, 2, 2, 2])
        
        # 移除最后的全连接层
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-2])
    
    def forward(self, x):
        # 提取多尺度特征
        features = []
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        features.append(x)  # 1/2
        
        x = self.resnet.maxpool(x)
        features.append(x)  # 1/4
        
        x = self.resnet.layer1(x)
        features.append(x)  # 1/8
        
        x = self.resnet.layer2(x)
        features.append(x)  # 1/16
        
        x = self.resnet.layer3(x)
        features.append(x)  # 1/32
        
        x = self.resnet.layer4(x)
        features.append(x)  # 1/32
        
        return features


def extract_patch(feature_map, center_points, size=4):
    """
    从特征图中提取patch
    :param feature_map: 特征图 [B, C, H, W]
    :param center_points: 中心点坐标 [2, N]
    :param size: patch大小
    :return: 提取的patches [N, C, size, size]
    """
    left_top = torch.floor(center_points - size/2)
    right_bottom = torch.floor(center_points + size/2)
    patch_list = []
    
    for i in range(center_points.shape[1]):
        left = int(left_top[0, i].item())
        top = int(left_top[1, i].item())
        right = int(right_bottom[0, i].item())
        bottom = int(right_bottom[1, i].item())
        
        patch = feature_map[:, :, top:bottom, left:right]
        assert patch.shape == (feature_map.size(0), feature_map.size(1), size, size)
        patch_list.append(patch)
    
    # 将patch列表转换为张量
    patch_tensor = torch.stack(patch_list)
    return patch_tensor


def fine_process(coarse_pc_score, coarse_pc_feature, coarse_img_feature):
    """
    精细处理
    :param coarse_pc_score: 粗点云得分
    :param coarse_pc_feature: 粗点云特征
    :param coarse_img_feature: 粗图像特征
    :return: 精细坐标和点云索引
    """
    coarse_pc_score = torch.squeeze(coarse_pc_score)
    pc_inline_index = torch.where(coarse_pc_score >= 0.9)[0]
    
    coarse_pc_inline_feature = coarse_pc_feature[:, pc_inline_index.long()]  # [C, N]
    coarse_img_feature_flatten = torch.squeeze(rearrange(coarse_img_feature, 'b c h w -> b c (h w)'))
    
    # 计算特征距离
    coarse_feature_distance = 1 - torch.sum(coarse_img_feature_flatten.unsqueeze(-1) * coarse_pc_inline_feature.unsqueeze(-2), dim=0)
    
    # 找到最小距离的索引
    corr_img_index = torch.argmin(coarse_feature_distance, dim=0)
    
    # 计算图像坐标
    img_x = torch.linspace(0, coarse_img_feature.size(-1)-1, coarse_img_feature.size(-1)).view(1,-1).expand(coarse_img_feature.size(-2), coarse_img_feature.size(-1)).unsqueeze(0).cuda()
    img_y = torch.linspace(0, coarse_img_feature.size(-2)-1, coarse_img_feature.size(-2)).view(-1,1).expand(coarse_img_feature.size(-2), coarse_img_feature.size(-1)).unsqueeze(0).cuda()
    img_xy = rearrange(torch.cat((img_x, img_y), dim=0), 'c h w -> c (h w)')
    
    # 获取对应坐标
    coarse_xy = img_xy[:, corr_img_index]
    
    # 过滤边界点
    coarse_img_mask = (coarse_xy[0] >= 2) & (coarse_xy[0] <= 62) & (coarse_xy[1] <= 18) & (coarse_xy[1] >= 2)
    coarse_xy_inline = coarse_xy[:, coarse_img_mask]
    pc_inline_index = pc_inline_index[coarse_img_mask]
    
    return coarse_xy_inline, pc_inline_index


# ResNet基本块
class BasicBlock(nn.Module):
    expansion = 1
    
    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


# ResNet
class ResNet(nn.Module):
    def __init__(self, in_channels, block, layers, num_classes=1000, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None,
                 norm_layer=None):
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        
        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(in_channels, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                      dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                      dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                      dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock) and m.bn2.weight is not None:
                    nn.init.constant_(m.bn2.weight, 0)
    
    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )
        
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                           self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                               base_width=self.base_width, dilation=self.dilation,
                               norm_layer=norm_layer))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x


# 辅助函数
def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False) 
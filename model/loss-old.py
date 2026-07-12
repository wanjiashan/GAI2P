# from numpy import positive
import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
from einops import rearrange
from scipy import ndimage

def fine_circle_loss(fine_img_feature,fine_pc_feature, relative_index, num_kpt = 64):
    m = 0.2
    gamma = 5
    

    fine_img_feature_flatten = rearrange(fine_img_feature, 'n c h w -> n c (h w)')
    fine_pc_feature = fine_pc_feature.unsqueeze(-1)
    # print(fine_img_feature.shape, fine_pc_feature.shape) [128, 64, 16] [128, 64, 1]
    dist = torch.cosine_similarity(fine_img_feature_flatten.unsqueeze(-1), fine_pc_feature.unsqueeze(-2))
    # print(dist.max(), dist.min())
    label = torch.zeros(num_kpt, 16).cuda()
    index = torch.arange(0, num_kpt, 1).cuda()
    true_index = torch.cat((index.unsqueeze(1), relative_index.unsqueeze(1)), 1)
    label[true_index[:, 0], true_index[:, 1]] = 1
    
    # inv_label_np = 1 - np.array(label.cpu().numpy()).reshape([num_kpt, 4, 4])
    # On_list = []
    # for i in range(inv_label_np.shape[0]):
    #     dist_pixel = ndimage.distance_transform_edt(inv_label_np[i])
    #     inv_norm_dist_pixel = 1 - normalize_distance(dist_pixel)
    #     inv_norm_dist_pixel[inv_norm_dist_pixel == 1] = 0
    #     On_list.append(inv_norm_dist_pixel)
    # On_list = torch.from_numpy(np.array(On_list).reshape([num_kpt, 16])).cuda()  

    # label = label.cuda()
    dist = torch.squeeze(dist)
    pos = label
    neg = 1 - label
    sp = dist * pos
    sn = dist * neg
    ap = torch.relu(-sp.detach() + pos + pos * m)
    # an = torch.relu(sn.detach() + neg * m - On_list)
    an = torch.relu(sn.detach() + neg * m)
    delta_p = 1 - m
    delta_n = m

    logit_p = - ap * (sp - pos * delta_p) * gamma
    logit_n = an * (sn - neg * delta_n) * gamma
    # print(logit_n.max(), logit_p.max())
    loss_p = torch.sum(torch.exp(logit_p) * pos, dim=-1)
    loss_n = torch.sum(torch.exp(logit_n) * neg, dim=-1)
    loss = torch.mean(torch.log(1 + loss_n * loss_p))
    return loss
        
def overlap_loss(inline_pc_score, outline_pc_score):
    bce_loss = nn.BCELoss()
    pos_label = torch.ones(inline_pc_score.shape[0]).cuda()
    neg_label = torch.zeros(outline_pc_score.shape[0]).cuda()
    label = torch.cat((pos_label, neg_label), 0)
    score = torch.cat((inline_pc_score, outline_pc_score), 0)
    loss = bce_loss(score, label)
    return loss

def normalize_distance(distance_matrix):
    max_arr = np.max(distance_matrix)
    min_arr = np.min(distance_matrix)

    normalized_arr = (distance_matrix - min_arr) / (max_arr - min_arr) 
    return normalized_arr

def desc_loss(img_features, pc_features, correspondence_mask, pos_margin=0.2, neg_margin=0.8):
    """
    描述符损失函数
    :param img_features: 图像特征 [C, N]
    :param pc_features: 点云特征 [C, N]
    :param correspondence_mask: 对应关系掩码 [N, N]
    :param pos_margin: 正样本边界
    :param neg_margin: 负样本边界
    :return: 损失值和距离矩阵
    """
    # 计算特征距离
    dist = 1 - torch.sum(img_features.unsqueeze(-1) * pc_features.unsqueeze(-2), dim=0)
    
    # 正样本损失
    pos_mask = correspondence_mask > 0
    pos_dist = dist[pos_mask]
    pos_loss = torch.mean(torch.clamp(pos_dist - pos_margin, min=0))
    
    # 负样本损失
    neg_mask = correspondence_mask == 0
    neg_dist = dist[neg_mask]
    neg_loss = torch.mean(torch.clamp(neg_margin - neg_dist, min=0))
    
    # 总损失
    loss = pos_loss + neg_loss
    
    return loss, dist

def cal_acc(img_features,pc_features,mask):
    dist=torch.sum((img_features.unsqueeze(-1)-pc_features.unsqueeze(-2))**2,dim=1) #(B,N,N)
    furthest_positive,_=torch.max(dist*mask,dim=1)
    closest_negative,_=torch.min(dist+1e5*mask,dim=1)
    '''print(furthest_positive)
    print(closest_negative)
    print(torch.max(torch.sum(mask,dim=1)))
    assert False'''
    diff=furthest_positive-closest_negative
    accuracy=(diff<0).sum(dim=1)/dist.size(1)
    return accuracy
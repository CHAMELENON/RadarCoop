# -*- coding: utf-8 -*-
# Author: OpenPCDet, Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
# from pytorch3d.loss import chamfer_distance
from opencood.repk.Chamfer3D.dist_chamfer_3D import chamfer_3DDist
from opencood.pcdet_utils.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu

def extract_points_in_boxes(enhanced_radar, gt_box):
    """
    Args:
        enhanced_radar: (N, 3) point cloud
        gt_box: (M, 8, 3) 3D boxes (8 corners each)

    Returns:
        Tensor: (K, 3) all points inside any of the boxes, where K is the total number of such points.
                Returns empty tensor of shape (0, 3) if no points are inside any box.
    """
    N = enhanced_radar.shape[0]
    M = gt_box.shape[0]

    # (M, 3)
    box_min = gt_box.min(dim=1).values
    box_max = gt_box.max(dim=1).values

    # (N, 3) -> (N, 1, 3) for broadcasting
    points = enhanced_radar.unsqueeze(1)  # (N, 1, 3)

    # (M, 3) -> (1, M, 3)
    min_vals = box_min.unsqueeze(0)       # (1, M, 3)
    max_vals = box_max.unsqueeze(0)       # (1, M, 3)

    # (N, M, 3): check if point is within [min, max] for each box and each dim
    inside = (points >= min_vals) & (points <= max_vals)  # bool tensor

    # (N, M): all 3 dims must be inside
    inside = inside.all(dim=2)  # (N, M)

    # (N,): True if point is inside *any* box
    inside_any_box = inside.any(dim=1)  # (N,)

    # Extract all points that are inside any of the boxes
    points_in_any_box = enhanced_radar[inside_any_box]  # (K, 3)

    return points_in_any_box




class WeightedSmoothL1Loss(nn.Module):
    """
    Code-wise Weighted Smooth L1 Loss modified based on fvcore.nn.smooth_l1_loss
    https://github.com/facebookresearch/fvcore/blob/master/fvcore/nn/smooth_l1_loss.py
                  | 0.5 * x ** 2 / beta   if abs(x) < beta
    smoothl1(x) = |
                  | abs(x) - 0.5 * beta   otherwise,
    where x = input - target.
    """
    def __init__(self, beta: float = 1.0 / 9.0, code_weights: list = None):
        """
        Args:
            beta: Scalar float.
                L1 to L2 change point.
                For beta values < 1e-5, L1 loss is computed.
            code_weights: (#codes) float list if not None.
                Code-wise weights.
        """
        super(WeightedSmoothL1Loss, self).__init__()
        self.beta = beta
        if code_weights is not None:
            self.code_weights = np.array(code_weights, dtype=np.float32)
            self.code_weights = torch.from_numpy(self.code_weights).cuda()

    @staticmethod
    def smooth_l1_loss(diff, beta):
        if beta < 1e-5:
            loss = torch.abs(diff)
        else:
            n = torch.abs(diff)
            loss = torch.where(n < beta, 0.5 * n ** 2 / beta, n - 0.5 * beta)

        return loss

    def forward(self, input: torch.Tensor,
                target: torch.Tensor, weights: torch.Tensor = None):
        """
        Args:
            input: (B, #anchors, #codes) float tensor.
                Ecoded predicted locations of objects.
            target: (B, #anchors, #codes) float tensor.
                Regression targets.
            weights: (B, #anchors) float tensor if not None.

        Returns:
            loss: (B, #anchors) float tensor.
                Weighted smooth l1 loss without reduction.
        """
        target = torch.where(torch.isnan(target), input, target)  # ignore nan targets

        diff = input - target
        loss = self.smooth_l1_loss(diff, self.beta)

        # anchor-wise weighting
        if weights is not None:
            assert weights.shape[0] == loss.shape[0] and weights.shape[1] == loss.shape[1]
            loss = loss * weights.unsqueeze(-1)

        return loss


class PointPillarLossPureRadar(nn.Module):
    def __init__(self, args):
        super(PointPillarLossPureRadar, self).__init__()
        self.reg_loss_func = WeightedSmoothL1Loss()
        self.alpha = 0.25
        self.gamma = 2.0

        self.cls_weight = args['cls_weight']
        self.pillar_loss = args['pillar_loss']
        self.fused_loss = args['fused_loss']
        self.reg_coe = args['reg']
        self.flow_weight = args['flow_weight'] if 'flow_weight' in args else 1.0
        self.loss_dict = {}
        self.use_dir = False
        self.chamfer_weight = args['chamfer_weight']
        self.regualtion_weight = args['regulation_weight']

    def forward(self, output_dict, batch_dict, prefix=''):
        """
        Parameters
        ----------
        output_dict : dict
        target_dict : dict

        cls_label -> one_hot label
        """
        target_dict = batch_dict['label_dict']
        rm = output_dict['rm{}'.format(prefix)]  # [B, 14, 50, 176]
        psm = output_dict['psm{}'.format(prefix)] # [B, 2, 50, 176]
        targets = target_dict['targets']

        cls_preds = psm.permute(0, 2, 3, 1).contiguous() # N, C, H, W -> N, H, W, C

        box_cls_labels = target_dict['pos_equal_one']  # [B, 50, 176, 2]
        box_cls_labels = box_cls_labels.view(psm.shape[0], -1).contiguous()

        positives = box_cls_labels > 0
        negatives = box_cls_labels == 0
        negative_cls_weights = negatives * 1.0
        cls_weights = (negative_cls_weights + 1.0 * positives).float()
        reg_weights = positives.float()

        pos_normalizer = positives.sum(1, keepdim=True).float()
        reg_weights /= torch.clamp(pos_normalizer, min=1.0)
        cls_weights /= torch.clamp(pos_normalizer, min=1.0)
        cls_targets = box_cls_labels
        one_hot_targets = torch.zeros(*list(cls_targets.shape), 2, dtype=cls_preds.dtype, device=cls_targets.device)
        one_hot_targets.scatter_(-1, cls_targets.unsqueeze(dim=-1).long(), 1.0)
        cls_preds = cls_preds.view(psm.shape[0], -1, 1)
        one_hot_targets = one_hot_targets[..., 1:]
        
        cls_loss_src = self.cls_loss_func(cls_preds, one_hot_targets, weights=cls_weights)  # [N, M]
        cls_loss = cls_loss_src.sum() / psm.shape[0]
        conf_loss = cls_loss * self.cls_weight

        # regression
        rm = rm.permute(0, 2, 3, 1).contiguous()
        rm = rm.view(rm.size(0), -1, 7)
        targets = targets.view(targets.size(0), -1, 7)
        box_preds_sin, reg_targets_sin = self.add_sin_difference(rm, targets)
        loc_loss_src = self.reg_loss_func(box_preds_sin, reg_targets_sin, weights=reg_weights)
            
        reg_loss = loc_loss_src.sum() / rm.shape[0]
        reg_loss *= self.reg_coe

        # flow feature
        if 'flow' in output_dict:
            ego_flow = output_dict['flow']
            ego_flow_loss = self.smooth_l1_loss(ego_flow, 0)
            ego_flow_loss = ego_flow_loss.mean() / ego_flow.shape[0]
            ego_flow_loss *= self.flow_weight
        else:
            ego_flow_loss = 0


        # --- 知识蒸馏特征损失 ---
        fused_kd_loss = torch.tensor(0., device=rm.device)
        pillar_kd_loss = torch.tensor(0., device=rm.device)
        if 'teacher_output_dict' in output_dict:
            # fused feature KD
            if 'fused_feature' in output_dict and 'fused_feature' in output_dict['teacher_output_dict']:
                student_fused = output_dict['fused_feature']
                teacher_fused = output_dict['teacher_output_dict']['fused_feature']
                fused_kd_loss = F.mse_loss(student_fused, teacher_fused) * self.fused_loss
            # pillar feature KD
            if 'pillar_features' in output_dict and 'pillar_features' in output_dict['teacher_output_dict']:
                student_pillar = output_dict['pillar_features']
                teacher_pillar = output_dict['teacher_output_dict']['pillar_features']
                if student_pillar.shape==teacher_pillar.shape:
                    pillar_kd_loss = F.mse_loss(student_pillar, teacher_pillar) * self.pillar_loss
        # regulation Loss
        regulation_loss = output_dict['regulation_loss'] * self.regualtion_weight if 'regulation_loss' in output_dict else 0

        # chamfer_loss
        chamfer_loss = 0
        if 'enhanced_radar' in output_dict and 'lidar_bbx' in output_dict:
            radar_point = batch_dict['projected_radar']
            lidar_point = batch_dict['projected_lidar']
            
            # 将radar提取出框内的点
            record_len = batch_dict['record_len']
            batch = len(record_len)
            
            gt_box = batch_dict['boxes_3d'] # N*8*4
            
            lidar_bbx_list =[]
            radar_bbx_list = []
            for i in range(batch):
                lidar_mask = (lidar_point[:, -1] >= sum(record_len[:i])) & (lidar_point[:, -1] < sum(record_len[:i+1]))
                lidar_batch = lidar_point[lidar_mask]
                radar_mask = (radar_point[:, -1] >= sum(record_len[:i])) & (radar_point[:, -1] < sum(record_len[:i+1]))
                radar_batch = radar_point[radar_mask]
                
                gt_box_batch = gt_box[gt_box[:,:,-1]==i].reshape(-1,8,4)[:,:,:3]  # M*8*3
                radar_bbx = extract_points_in_boxes(radar_batch[:,:3], gt_box_batch)  # list of (K_i, 3)
                lidar_bbx = extract_points_in_boxes(lidar_batch[:,:3], gt_box_batch)  # list of (K_i, 3)
                lidar_bbx_list.append(lidar_bbx)
                radar_bbx_list.append(radar_bbx)
                
            lidar_xyz = torch.cat(lidar_bbx_list,dim=0).unsqueeze(0)
            radar_xyz = torch.cat(radar_bbx_list,dim=0).unsqueeze(0)
            
            chamfer_dist = chamfer_3DDist()
            dist1, dist2, _, _ = chamfer_dist(lidar_xyz, radar_xyz)

            chamfer_loss += (dist1.mean() + dist2.mean())

            max_cav = sum(record_len)
            
            chamfer_loss = chamfer_loss / max_cav * self.chamfer_weight

        total_loss = reg_loss + conf_loss + ego_flow_loss + chamfer_loss + regulation_loss + pillar_kd_loss + fused_kd_loss

        self.loss_dict.update({'total_loss{}'.format(prefix): total_loss,
                               'reg_loss{}'.format(prefix): reg_loss,
                               'conf_loss{}'.format(prefix): conf_loss,
                               'chamfer_loss{}'.format(prefix): chamfer_loss,
                               'regulation_loss{}'.format(prefix): regulation_loss,
                               'fused_kd_loss{}'.format(prefix): fused_kd_loss,
                               'pillar_kd_loss{}'.format(prefix): pillar_kd_loss
                               })

        return total_loss

    def cls_loss_func(self, input: torch.Tensor,
                      target: torch.Tensor,
                      weights: torch.Tensor):
        """
        Args:
            input: (B, #anchors, #classes) float tensor.
                Predicted logits for each class
            target: (B, #anchors, #classes) float tensor.
                One-hot encoded classification targets
            weights: (B, #anchors) float tensor.
                Anchor-wise weights.

        Returns:
            weighted_loss: (B, #anchors, #classes) float tensor after weighting.
        """
        pred_sigmoid = torch.sigmoid(input)
        alpha_weight = target * self.alpha + (1 - target) * (1 - self.alpha)
        pt = target * (1.0 - pred_sigmoid) + (1.0 - target) * pred_sigmoid
        focal_weight = alpha_weight * torch.pow(pt, self.gamma)

        bce_loss = self.sigmoid_cross_entropy_with_logits(input, target)

        loss = focal_weight * bce_loss

        if weights.shape.__len__() == 2 or \
                (weights.shape.__len__() == 1 and target.shape.__len__() == 2):
            weights = weights.unsqueeze(-1)

        assert weights.shape.__len__() == loss.shape.__len__()

        return loss * weights

    @staticmethod
    def sigmoid_cross_entropy_with_logits(input: torch.Tensor, target: torch.Tensor):
        """ PyTorch Implementation for tf.nn.sigmoid_cross_entropy_with_logits:
            max(x, 0) - x * z + log(1 + exp(-abs(x))) in
            https://www.tensorflow.org/api_docs/python/tf/nn/sigmoid_cross_entropy_with_logits

        Args:
            input: (B, #anchors, #classes) float tensor.
                Predicted logits for each class
            target: (B, #anchors, #classes) float tensor.
                One-hot encoded classification targets

        Returns:
            loss: (B, #anchors, #classes) float tensor.
                Sigmoid cross entropy loss without reduction
        """
        loss = torch.clamp(input, min=0) - input * target + \
               torch.log1p(torch.exp(-torch.abs(input)))
        return loss

    @staticmethod
    def add_sin_difference(boxes1, boxes2, dim=6):
        assert dim != -1
        rad_pred_encoding = torch.sin(boxes1[..., dim:dim + 1]) * \
                            torch.cos(boxes2[..., dim:dim + 1])
        rad_tg_encoding = torch.cos(boxes1[..., dim:dim + 1]) * \
                          torch.sin(boxes2[..., dim:dim + 1])

        boxes1 = torch.cat([boxes1[..., :dim], rad_pred_encoding,
                            boxes1[..., dim + 1:]], dim=-1)
        boxes2 = torch.cat([boxes2[..., :dim], rad_tg_encoding,
                            boxes2[..., dim + 1:]], dim=-1)
        return boxes1, boxes2

    @staticmethod
    def smooth_l1_loss(diff, beta):
        if beta < 1e-5:
            loss = torch.abs(diff)
        else:
            n = torch.abs(diff)
            loss = torch.where(n < beta, 0.5 * n ** 2 / beta, n - 0.5 * beta)
        return loss


    def logging(self, epoch, batch_id, batch_len, writer = None):
        """
        Print out  the loss function for current iteration.

        Parameters
        ----------
        epoch : int
            Current epoch for training.
        batch_id : int
            The current batch.
        batch_len : int
            Total batch length in one iteration of training,
        writer : SummaryWriter
            Used to visualize on tensorboard
        """
        total_loss = [v.item() for k, v in self.loss_dict.items() if 'total_loss' in k]
        if len(total_loss) > 1:
            total_loss = sum(total_loss)
        else:
            total_loss = total_loss[0]
        reg_loss = self.loss_dict['reg_loss']
        conf_loss = self.loss_dict['conf_loss']

        print_msg = "[epoch {}][{}/{}], || Loss: {:.2f} ||".format(epoch, batch_id + 1, batch_len, total_loss)
        for k, v in self.loss_dict.items():
            print_msg += '{}: {:.2f} | '.format(k.replace('_loss', '').replace('_single', ''), v.item())

        # print_msg = ("[epoch %d][%d/%d], || Loss: %.4f || Conf Loss: %.4f"
        #             " || Loc Loss: %.4f" % (
        #                 epoch, batch_id + 1, batch_len,
        #                 total_loss.item(), conf_loss.item(), reg_loss.item()))
        
        if self.use_dir:
            dir_loss = self.loss_dict['dir_loss']
            print_msg += " || Dir Loss: %.4f" % dir_loss.item()

        print(print_msg)

        if not writer is None:
            for k, v in self.loss_dict.items():
                writer.add_scalar(k, v.item(), epoch*batch_len + batch_id)
            # writer.add_scalar('Regression_loss', reg_loss.item(),
            #                 epoch*batch_len + batch_id)
            # writer.add_scalar('Confidence_loss', conf_loss.item(),
            #                 epoch*batch_len + batch_id)
                            
            if self.use_dir:
                writer.add_scalar('dir_loss', dir_loss.item(),
                            epoch*batch_len + batch_id)


    def _forward(self, output_dict, target_dict, prefix=''):
        """
        Parameters
        ----------
        output_dict : dict
        target_dict : dict

        cls_label -> one_hot label
        """
        rm = output_dict['rm{}'.format(prefix)]  # [B, 14, 50, 176]
        psm = output_dict['psm{}'.format(prefix)] # [B, 2, 50, 176]
        targets = target_dict['targets']

        cls_preds = psm.permute(0, 2, 3, 1).contiguous() # N, C, H, W -> N, H, W, C

        box_cls_labels = target_dict['pos_equal_one']  # [B, 50, 176, 2]
        box_cls_labels = box_cls_labels.view(psm.shape[0], -1).contiguous()

        positives = box_cls_labels > 0
        negatives = box_cls_labels == 0
        negative_cls_weights = negatives * 1.0
        cls_weights = (negative_cls_weights + 1.0 * positives).float()
        reg_weights = positives.float()

        pos_normalizer = positives.sum(1, keepdim=True).float()
        reg_weights /= torch.clamp(pos_normalizer, min=1.0)
        cls_weights /= torch.clamp(pos_normalizer, min=1.0)
        cls_targets = box_cls_labels
        one_hot_targets = torch.zeros(*list(cls_targets.shape), 2, dtype=cls_preds.dtype, device=cls_targets.device)
        one_hot_targets.scatter_(-1, cls_targets.unsqueeze(dim=-1).long(), 1.0)
        cls_preds = cls_preds.view(psm.shape[0], -1, 1)
        one_hot_targets = one_hot_targets[..., 1:]
        
        cls_loss_src = self.cls_loss_func(cls_preds, one_hot_targets, weights=cls_weights)  # [N, M]
        cls_loss = cls_loss_src.sum() / psm.shape[0]
        conf_loss = cls_loss * self.cls_weight

        # regression
        rm = rm.permute(0, 2, 3, 1).contiguous()
        rm = rm.view(rm.size(0), -1, 7)
        targets = targets.view(targets.size(0), -1, 7)
        box_preds_sin, reg_targets_sin = self.add_sin_difference(rm, targets)
        loc_loss_src = self.reg_loss_func(box_preds_sin, reg_targets_sin, weights=reg_weights)
            
        reg_loss = loc_loss_src.sum() / rm.shape[0]
        reg_loss *= self.reg_coe

        total_loss = conf_loss
        # total_loss = reg_loss + conf_loss

        #print('psm: ', psm.shape, cls_preds.shape)
        #print('rm: ', rm.shape, box_preds_sin.shape)

        self.loss_dict.update({'total_loss{}'.format(prefix): total_loss,
                               #'reg_loss{}'.format(prefix): reg_loss,
                               'conf_loss{}'.format(prefix): conf_loss})

        return total_loss

    def _logging(self, epoch, batch_id, batch_len, writer = None):
        """
        Print out  the loss function for current iteration.

        Parameters
        ----------
        epoch : int
            Current epoch for training.
        batch_id : int
            The current batch.
        batch_len : int
            Total batch length in one iteration of training,
        writer : SummaryWriter
            Used to visualize on tensorboard
        """
        total_loss = [v.item() for k, v in self.loss_dict.items() if 'total_loss' in k]
        if len(total_loss) > 1:
            total_loss = sum(total_loss)
        else:
            total_loss = total_loss[0]
        #reg_loss = self.loss_dict['reg_loss']
        conf_loss = self.loss_dict['conf_loss']

        print_msg = "[epoch {}][{}/{}], || Loss: {:.2f} ||".format(epoch, batch_id + 1, batch_len, total_loss)
        for k, v in self.loss_dict.items():
            print_msg += '{}: {:.2f} | '.format(k.replace('_loss', '').replace('_single', ''), v.item())

        # print_msg = ("[epoch %d][%d/%d], || Loss: %.4f || Conf Loss: %.4f"
        #             " || Loc Loss: %.4f" % (
        #                 epoch, batch_id + 1, batch_len,
        #                 total_loss.item(), conf_loss.item(), reg_loss.item()))
        
        if self.use_dir:
            dir_loss = self.loss_dict['dir_loss']
            print_msg += " || Dir Loss: %.4f" % dir_loss.item()

        print(print_msg)

        if not writer is None:
            for k, v in self.loss_dict.items():
                writer.add_scalar(k, v.item(), epoch*batch_len + batch_id)
            # writer.add_scalar('Regression_loss', reg_loss.item(),
            #                 epoch*batch_len + batch_id)
            # writer.add_scalar('Confidence_loss', conf_loss.item(),
            #                 epoch*batch_len + batch_id)
                            
            if self.use_dir:
                writer.add_scalar('dir_loss', dir_loss.item(),
                            epoch*batch_len + batch_id)

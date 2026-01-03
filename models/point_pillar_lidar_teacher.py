import torch
import torch.nn as nn
from einops import rearrange, repeat
import numpy as np
from opencood.models.common_modules.pillar_vfe import PillarVFE
from opencood.models.common_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.common_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.common_modules.downsample_conv import DownsampleConv
from opencood.models.common_modules.naive_compress import NaiveCompressor
from opencood.data_utils.pre_processor import build_preprocessor
from opencood.models.cobevt_modules.vehicle_fusion_4_1 import ERMVPFusionEncoder
from opencood.models.cobevt_modules.fuse_utils import regroup

import matplotlib.pyplot as plt
import numpy as np
import os
import time

def visualize_regroup_and_fused(fused_feature, regroup_feature, save_dir=None):
    """
    fused_feature: [1, 256, 48, 176]
    regroup_feature: [1, 5, 256, 48, 176]
    save_dir: 保存图片的文件夹
    """
    save_dir = os.path.join("visualization", save_dir)
    fused_map = fused_feature[0].mean(0).cpu().numpy()         # [48, 176]
    fused_map = (fused_map - fused_map.min()) / (fused_map.max() - fused_map.min() + 1e-6)

    plt.figure(figsize=(18, 8))
    valid_idx = 0
    for i in range(regroup_feature.shape[1]):
        regroup_map = regroup_feature[0, i].mean(0).cpu().numpy()  # [48, 176]
        if np.sum(regroup_map) == 0:
            continue
        regroup_map = (regroup_map - regroup_map.min()) / (regroup_map.max() - regroup_map.min() + 1e-6)
        plt.subplot(2, 3, valid_idx + 1)
        plt.imshow(regroup_map, cmap='viridis', vmin=0, vmax=1)
        plt.title(f'Regroup Feature [0,{i}]')
        plt.axis('off')
        valid_idx += 1
        if valid_idx >= 5:
            break

    # 最后一个子图放 fused_feature
    plt.subplot(2, 3, 6)
    plt.imshow(fused_map, cmap='viridis', vmin=0, vmax=1)
    plt.title('Fused Feature')
    plt.axis('off')

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'fused_regroup_{int(time.time()*1000)}.png')
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def visualize_all_batch_spatial_features(spatial_features, save_dir="visualization/batch_spatial_features"):
    """
    spatial_features: [N, C, H, W]
    """
    os.makedirs(save_dir, exist_ok=True)
    N = spatial_features.shape[0]
    plt.figure(figsize=(4*N, 4))
    for i in range(N):
        feat = spatial_features[i].mean(0).cpu().numpy()  # [H, W]
        feat = (feat - feat.min()) / (feat.max() - feat.min() + 1e-6)
        plt.subplot(1, N, i+1)
        plt.imshow(feat, cmap='viridis', vmin=0, vmax=1)
        plt.title(f'Batch {i}')
        plt.axis('off')
    plt.tight_layout()
    save_path = os.path.join(save_dir, f"spatial_features_{int(time.time()*1000)}.png")
    plt.savefig(save_path)
    plt.close()



class PointPillarLidarTeacher(nn.Module):
    def __init__(self, args):
        super(PointPillarLidarTeacher, self).__init__()
        
        self.modality = 'processed_lidar'
        if 'use_modality' in args.keys():
            self.modality = args['use_modality']
        self.pre_processor = build_preprocessor(args['preprocess'], train=True)
        self.max_cav = args['max_cav']
        # PIllar VFE
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)
        # used to downsample the feature map for efficient computation
        self.shrink_flag = False
        if 'shrink_header' in args:
            self.shrink_flag = True
            self.shrink_conv = DownsampleConv(args['shrink_header'])
        self.compression = False

        if args['compression'] > 0:
            self.compression = True
            self.naive_compressor = NaiveCompressor(256, args['compression'])

        self.fusion_net = ERMVPFusionEncoder(args['fusion_net'])

        self.cls_head = nn.Conv2d(128 * 2, args['anchor_number'],
                                  kernel_size=1)
        self.reg_head = nn.Conv2d(128 * 2, 7 * args['anchor_number'],
                                  kernel_size=1)

        if args['backbone_fix']:
            self.backbone_fix()

    def backbone_fix(self):
        """
        Fix the parameters of backbone during finetune on timedelay。
        """
        for p in self.pillar_vfe.parameters():
            p.requires_grad = False

        for p in self.scatter.parameters():
            p.requires_grad = False

        for p in self.backbone.parameters():
            p.requires_grad = False

        if self.compression:
            for p in self.naive_compressor.parameters():
                p.requires_grad = False
        if self.shrink_flag:
            for p in self.shrink_conv.parameters():
                p.requires_grad = False

        for p in self.cls_head.parameters():
            p.requires_grad = False
        for p in self.reg_head.parameters():
            p.requires_grad = False

    def convert_points_to_voxel(self, batch_dict):
        device = batch_dict['projected_lidar'].device
        # lidar_np = batch_dict['projected_lidar'].cpu().numpy()
        radar_np = batch_dict['projected_lidar'].detach().cpu().numpy()
        record_len = batch_dict['record_len']
        max_cav = sum(record_len).item()

        # lidar_dict_list = []
        radar_dict_list = []

        for i in range(max_cav):
            # lidar_dict = self.pre_processor.preprocess(lidar_np[lidar_np[:,-1]==i][:,:4])
            radar_dict = self.pre_processor.preprocess(radar_np[radar_np[:,-1]==i][:,:4])
            # lidar_dict['voxel_coords']=np.hstack([np.ones((lidar_dict['voxel_coords'].shape[0], 1))*i, lidar_dict['voxel_coords']])
            radar_dict['voxel_coords']=np.hstack([np.ones((radar_dict['voxel_coords'].shape[0], 1))*i, radar_dict['voxel_coords']])
            # lidar_dict_list.append(lidar_dict)
            radar_dict_list.append(radar_dict)
        # batch_dict['voxel_features'] = torch.cat([torch.tensor(item['voxel_features']) for item in lidar_dict_list],0).to(device)
        # batch_dict['voxel_coords'] = torch.cat([torch.tensor(item['voxel_coords']) for item in lidar_dict_list],0).to(device)
        # batch_dict['voxel_num_points'] = torch.cat([torch.tensor(item['voxel_num_points']) for item in lidar_dict_list],0).to(device)
        batch_dict['lidar_voxel_features'] = torch.cat([torch.tensor(item['voxel_features'], requires_grad=True) for item in radar_dict_list],0).to(device)
        batch_dict['lidar_voxel_coords'] = torch.cat([torch.tensor(item['voxel_coords']) for item in radar_dict_list],0).to(device)
        batch_dict['lidar_voxel_num_points'] = torch.cat([torch.tensor(item['voxel_num_points']) for item in radar_dict_list],0).to(device)
        return batch_dict

    def forward(self, data_dict):
        data_dict = self.convert_points_to_voxel(data_dict)
        record_len = data_dict['record_len']

        voxel_features = data_dict['lidar_voxel_features']
        voxel_coords = data_dict['lidar_voxel_coords']
        voxel_num_points = data_dict['lidar_voxel_num_points']
        record_len = data_dict['record_len']

        batch_dict = {'voxel_features': voxel_features,
                      'voxel_coords': voxel_coords,
                      'voxel_num_points': voxel_num_points,
                      'record_len': record_len}
        # n, 4 -> n, c
        batch_dict = self.pillar_vfe(batch_dict)
        # n, c -> N, C, H, W
        batch_dict = self.scatter(batch_dict)

        comm_rates = batch_dict['spatial_features'].count_nonzero().item()
        batch_dict = self.backbone(batch_dict)

        spatial_features_2d = batch_dict['spatial_features_2d']
        # downsample feature to reduce memory
        if self.shrink_flag:
            spatial_features_2d = self.shrink_conv(spatial_features_2d)
        # compressor
        if self.compression:
            spatial_features_2d = self.naive_compressor(spatial_features_2d)

        # N, C, H, W -> B,  L, C, H, W
        regroup_feature, mask = regroup(spatial_features_2d,
                                        record_len,
                                        self.max_cav)
        com_mask = mask.unsqueeze(1).unsqueeze(2).unsqueeze(3)
        com_mask = repeat(com_mask,
                          'b h w c l -> b (h new_h) (w new_w) c l',
                          new_h=regroup_feature.shape[3],
                          new_w=regroup_feature.shape[4])

        fused_feature = self.fusion_net(regroup_feature, com_mask)

        psm = self.cls_head(fused_feature)
        rm = self.reg_head(fused_feature)

        output_dict = {'psm': psm,
                       'rm': rm}

        output_dict.update({
            'mask': 0,
            'each_mask': 0,
            'comm_rate': comm_rates,
            'fused_feature': fused_feature,
            'pillar_features': spatial_features_2d
        })

        return output_dict
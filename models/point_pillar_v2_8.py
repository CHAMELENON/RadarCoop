import torch
import torch.nn as nn
from einops import rearrange, repeat
import numpy as np
from opencood.models.common_modules.pillar_vfe import PillarVFE
from opencood.models.common_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.common_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.common_modules.downsample_conv import DownsampleConv
from opencood.models.common_modules.naive_compress import NaiveCompressor
from opencood.models.cobevt_modules.swap_fusion_modules import SwapFusionEncoder
from opencood.models.cobevt_modules.fuse_utils import regroup
from visualization.visualize import visualize_features, visualize_bev_features, visualize_voxel_features_bev
from opencood.models.my_modules.mls_upsample import mls_upsample
from opencood.data_utils.pre_processor.sp_voxel_preprocessor import SpVoxelPreprocessor
from opencood.data_utils.pre_processor import build_preprocessor
from opencood.repk.repkpu import RepKPU
from opencood.repk.cfgs.upsampling.pu1k_args_8_12 import parse_pu1k_args


class PointPillarCoBEVTv28(nn.Module):
    def __init__(self, args):
        super(PointPillarCoBEVTv28, self).__init__()
        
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

        # 上采样的网络
        cfgs = parse_pu1k_args()
        self.upsample = RepKPU(cfgs)
        # checkpoint_path="/home/zzbhhh/ssd/zhk/adverse_weather/V2X-R-master/opencood/repk/checkpoint/ckpt-best.pth"
        # checkpoint = torch.load(checkpoint_path)
        # self.upsample.load_state_dict(checkpoint)

        if args['compression'] > 0:
            self.compression = True
            self.naive_compressor = NaiveCompressor(256, args['compression'])

        in_channels = 384
        self.conv_reduce = nn.Conv2d(
            in_channels * 2,
            in_channels,
            kernel_size=1,
            bias=False
        )
        self.bn = nn.BatchNorm2d(in_channels)

        self.fusion_net = SwapFusionEncoder(args['fax_fusion'])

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


    def point_enhance(self, batch_dict):
        radar_np = batch_dict['projected_radar'] # n, 5
        record_len = batch_dict['record_len']

        N = sum(record_len).item()
        loss_total =0

        enhanced_radar_list = []
        for i in range(N):
            radar_sample = radar_np[radar_np[:,-1]==i][:,:3] # 给点云
            if radar_sample.shape[0]==0:
                enhanced_radar_sample = torch.empty((0, 5), device=radar_np.device)
            elif radar_sample.shape[0]<100:
                enhanced_radar_sample = radar_sample
                enhanced_radar_sample = torch.cat([enhanced_radar_sample, torch.ones((enhanced_radar_sample.shape[0],2)).to(enhanced_radar_sample.device)*i],1)
                print("Radar points less than 100, skip upsampling")
            else:
                enhanced_radar_sample, loss = self.upsample(radar_sample.permute(1,0).unsqueeze(0))
                enhanced_radar_sample = enhanced_radar_sample.squeeze(0).permute(1,0)
                loss_total += loss
                enhanced_radar_sample = torch.cat([enhanced_radar_sample, torch.ones((enhanced_radar_sample.shape[0],2)).to(enhanced_radar_sample.device)*i],1)
            origin_radar_sample = radar_np[radar_np[:,-1]==i]
            enhanced_radar_list.append(torch.cat([enhanced_radar_sample, origin_radar_sample],0))

        enhanced_radar_np = torch.cat(enhanced_radar_list,0)

        batch_dict['projected_radar'] = enhanced_radar_np
        batch_dict['origin_radar'] = radar_np
        batch_dict['regulation_loss'] = loss_total / N
        return batch_dict

    def convert_points_to_voxel(self, batch_dict):
        device = batch_dict['projected_lidar'].device
        lidar_np = batch_dict['origin_radar'].cpu().numpy()
        radar_np = batch_dict['projected_radar'].detach().cpu().numpy()
        record_len = batch_dict['record_len']
        max_cav = sum(record_len).item()

        lidar_dict_list = []
        radar_dict_list = []

        for i in range(max_cav):
            lidar_dict = self.pre_processor.preprocess(lidar_np[lidar_np[:,-1]==i][:,:4])
            radar_dict = self.pre_processor.preprocess(radar_np[radar_np[:,-1]==i][:,:4])
            lidar_dict['voxel_coords']=np.hstack([np.ones((lidar_dict['voxel_coords'].shape[0], 1))*i, lidar_dict['voxel_coords']])
            radar_dict['voxel_coords']=np.hstack([np.ones((radar_dict['voxel_coords'].shape[0], 1))*i, radar_dict['voxel_coords']])
            lidar_dict_list.append(lidar_dict)
            radar_dict_list.append(radar_dict)
        batch_dict['origin_voxel_features'] = torch.cat([torch.tensor(item['voxel_features']) for item in lidar_dict_list],0).to(device)
        batch_dict['origin_voxel_coords'] = torch.cat([torch.tensor(item['voxel_coords']) for item in lidar_dict_list],0).to(device)
        batch_dict['origin_voxel_num_points'] = torch.cat([torch.tensor(item['voxel_num_points']) for item in lidar_dict_list],0).to(device)
        batch_dict['radar_voxel_features'] = torch.cat([torch.tensor(item['voxel_features'], requires_grad=True) for item in radar_dict_list],0).to(device)
        batch_dict['radar_voxel_coords'] = torch.cat([torch.tensor(item['voxel_coords']) for item in radar_dict_list],0).to(device)
        batch_dict['radar_voxel_num_points'] = torch.cat([torch.tensor(item['voxel_num_points']) for item in radar_dict_list],0).to(device)
        return batch_dict
        
    def forward(self, data_dict):
        data_dict = self.point_enhance(data_dict)
        data_dict = self.convert_points_to_voxel(data_dict)

        record_len = data_dict['record_len']

        voxel_features = data_dict['radar_voxel_features']
        voxel_coords = data_dict['radar_voxel_coords']
        voxel_num_points = data_dict['radar_voxel_num_points']

        batch_dict = {'voxel_features': voxel_features,
                      'voxel_coords': voxel_coords,
                      'voxel_num_points': voxel_num_points,
                      'record_len': record_len}
        # n, 4 -> n, c
        batch_dict = self.pillar_vfe(batch_dict)
        # n, c -> N, C, H, W
        batch_dict = self.scatter(batch_dict)

        batch_dict = self.backbone(batch_dict)

        radar_spatial_features_2d = batch_dict['spatial_features_2d']



        voxel_features = data_dict['origin_voxel_features']
        voxel_coords = data_dict['origin_voxel_coords']
        voxel_num_points = data_dict['origin_voxel_num_points']

        origin_batch_dict = {'voxel_features': voxel_features,
                      'voxel_coords': voxel_coords,
                      'voxel_num_points': voxel_num_points,
                      'record_len': record_len}
        # n, 4 -> n, c
        origin_batch_dict = self.pillar_vfe(origin_batch_dict)
        # n, c -> N, C, H, W
        origin_batch_dict = self.scatter(origin_batch_dict)

        origin_batch_dict = self.backbone(origin_batch_dict)

        origin_spatial_features_2d = origin_batch_dict['spatial_features_2d']

        spatial_features_2d = torch.cat([radar_spatial_features_2d, origin_spatial_features_2d], dim=1)
        spatial_features_2d = self.conv_reduce(spatial_features_2d)
        spatial_features_2d = self.bn(spatial_features_2d)

        if self.shrink_flag:
            spatial_features_2d = self.shrink_conv(spatial_features_2d)
        # compressor
        if self.compression:
            spatial_features_2d = self.naive_compressor(spatial_features_2d)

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
            'regulation_loss': data_dict['regulation_loss'],
            'enhanced_radar': data_dict['projected_radar'],
            'lidar_bbx': data_dict['lidar_bbx']
        })

        return output_dict
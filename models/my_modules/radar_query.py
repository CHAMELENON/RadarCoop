import torch.nn as nn
import torch.nn.functional as F
import math
import torch
import random

class RadarQueryGen(nn.Module):
    def __init__(self, in_channels, query_dim=64, num_queries=64):
        """
        in_channels : C of radar BEV feature
        query_dim   : channel dimension of output queries
        num_queries : K
        """
        super().__init__()
        self.K = num_queries
        self.query_dim = query_dim

        # 1×1 conv 降维 + 非线性
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, query_dim, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=query_dim),
            nn.ReLU(inplace=True)
        )

        # 可学习的 query 位置向量 (K, query_dim)
        self.query_pos = nn.Parameter(torch.randn(self.K, query_dim))

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(query_dim)
        self.norm2 = nn.LayerNorm(query_dim)
        self.ffn = nn.Sequential(
            nn.Linear(query_dim, query_dim*2),
            nn.ReLU(),
            nn.Linear(query_dim*2, query_dim)
        )
    
    def forward(self, radar_bev):
        B, C, H, W = radar_bev.shape
        x = self.proj(radar_bev)                                # B C H W
        x_flat = x.flatten(2).transpose(1, 2)                   # B L C
        q = self.query_pos.unsqueeze(0).expand(B, -1, -1)       # B K C

        attn_out, _ = self.cross_attn(q, x_flat, x_flat)        # B K C
        attn_out = self.norm1(attn_out + q)                     # 残差
        out = self.norm2(attn_out + self.ffn(attn_out))         # FFN 残差
        return out   
    

class QueryMask(nn.Module):
    def __init__(self, query_dim, bev_channels, num_heads=8, comm_volume=25):
        """
        query_dim  : Radar Query 的通道数
        bev_channels : LiDAR BEV 的通道数
        num_heads : 多头注意力头数
        """
        super().__init__()
        self.query_dim   = query_dim
        self.bev_channels = bev_channels
        self.num_heads   = num_heads
        self.comm_volume = comm_volume
        assert query_dim % num_heads == 0 and bev_channels % num_heads == 0

        # 1×1 卷积把 BEV 通道对齐到 query_dim，便于注意力
        self.bev_proj = nn.Conv2d(bev_channels, query_dim, 1)

        # 多头交叉注意力 (query 来自 Radar Query，key/value 来自 BEV)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )

        # 把注意力结果再映射回 1 通道掩码
        self.mask_head = nn.Sequential(
            nn.Conv2d(query_dim, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1)
        )

    def forward(self, radar_query, lidar_batch_dict):
        """
        radar_query: (B, K, C_q)         K 个 Radar Query
        lidar_bev  : (B, C_bev, H, W)    LiDAR BEV
        return     : (B, 1, H, W)        软掩码 0~1
        """
        lidar_bev = lidar_batch_dict['spatial_features']
        record_len = lidar_batch_dict['record_len']
        B, K, C_q = radar_query.shape
        B, C_bev, H, W = lidar_bev.shape

        # 1. 把 BEV 通道对齐到 query_dim，并展平为序列
        bev_feat = self.bev_proj(lidar_bev)                    # (B, C_q, H, W)
        bev_flat = bev_feat.flatten(2).transpose(1, 2)         # (B, H*W, C_q)

        # 2. 交叉注意力：query=radar_query，key/value=bev_flat
        attn_out, _ = self.cross_attn(radar_query, bev_flat, bev_flat)
        # attn_out: (B, K, C_q)

        # 3. 把注意力结果 reshape 回 (B, C_q, K) 并做 1×1 卷积 → 1 通道
        # 这里把 K 个 Query 做平均池化到 1×1，也可换成 sum/max
        attn_map = attn_out.mean(dim=1, keepdim=True).view(B, C_q, 1, 1)
        # 广播到 (B, C_q, H, W) 然后卷积
        mask_feat = attn_map.expand(-1, -1, H, W)              # (B, C_q, H, W)
        mask = self.mask_head(mask_feat)                       # (B, 1, H, W)

        if self.training:
            r=torch.rand(1).item()  # 均匀分布，0~1
            k=int(lidar_bev[0,0,:,:].numel()*r)
        else:
            k=min(int(2**self.comm_volume/4/C_bev),lidar_bev[0,0,:,:].numel())

        mask_flat = mask.view(B, -1)                           # (B, H*W)
        topk = torch.topk(mask_flat, k, dim=1)
        binary_mask = torch.zeros_like(mask_flat)
        binary_mask.scatter_(1, topk.indices, 1)
        binary_mask = binary_mask.view(B, 1, H, W)             # (B, 1, H, W)

        # 保证每个 batch 的第一个车辆（ego）mask全为1
        start = 0
        for num in record_len:
            binary_mask[start, :, :, :] = 1
            start += num

        # 用二值mask筛选lidar_bev
        filtered_lidar_bev = lidar_bev * binary_mask           # (B, C_bev, H, W)
        lidar_batch_dict['spatial_features'] = filtered_lidar_bev   



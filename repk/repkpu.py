import torch
import torch.nn as nn
from opencood.repk.decoder import Decoder,  Decoder_s
from opencood.repk.encoder import PointTransformer
import open3d as o3d
import numpy as np

class RepKPU(nn.Module):
    def __init__(self, cfgs):
        super().__init__()
        self.encoder = PointTransformer(cfgs)
        self.decoder = Decoder_s(cfgs) if cfgs.simple else Decoder(cfgs)
    
    def forward(self, pos):
        feat = self.encoder(pos) # 1*3*N
        return self.decoder(pos, feat) 


# class RepKPU_o(nn.Module):
#     def __init__(self, cfgs):
#         super().__init__()
#         self.r = cfgs.up_rate
#         self.dim = cfgs.out_dim
#         self.encoder = PointTransformer_o(cfgs)
#         self.neck = Decoder_o(cfgs)
#         self.skip_mlp = nn.Sequential(
#             nn.Conv1d(cfgs.out_dim + cfgs.trans_dim, cfgs.trans_dim, 1),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(cfgs.trans_dim, cfgs.trans_dim, 1),
#             nn.ReLU(inplace=True)
#         )
#         self.offset_mlp = nn.Sequential(
#             nn.Conv1d(cfgs.trans_dim, cfgs.trans_dim//2, 1),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(cfgs.trans_dim//2, 3, 1)
#         )

#     def forward(self, pos):
#         B, _, N = pos.shape
#         feat = self.encoder(pos) # (b, d, n)
#         disp_feat, reg_loss = self.neck(pos, feat)
#         disp_feat = self.skip_mlp(torch.cat([disp_feat, feat.unsqueeze(-1).repeat(1,1,1,self.r).view(B, self.dim, -1)], dim=1))
#         offset = torch.tanh(self.offset_mlp(disp_feat))
#         xyz_repeat = pos.unsqueeze(-1).repeat(1,1,1,self.r).view(B, 3, -1) # (b, 3, n*r)
#         upsampled_xyz = xyz_repeat + offset
#         return upsampled_xyz, reg_loss


if __name__ == "__main__":
    # input_pcd_path="/home/zzbhhh/ssd/datasets/v2x-r-e/test/2024_06_28_16_18_18/646/000318_radar.pcd"
    # pcd_data = o3d.io.read_point_cloud(input_pcd_path)

    # points_np = torch.tensor(np.asarray(pcd_data.points), dtype=torch.float32).cuda() # Shape: (N, 3) 或 (N, C) 其他属性

    # points_np = points_np.permute(1,0).unsqueeze(0)  # Shape: (1, 3, N)

    points_np = torch.ones([1,3,100]).to('cuda')


    from opencood.repk.cfgs.upsampling.pu1k_args import parse_pu1k_args
    checkpoint_path="/home/zzbhhh/ssd/zhk/adverse_weather/V2X-R-master/opencood/repk/checkpoint/ckpt-best.pth"
    checkpoint = torch.load(checkpoint_path)
    config = parse_pu1k_args()
    model = RepKPU(config).cuda()
    model.load_state_dict(checkpoint)
    model.train()
    new_pts, loss = model(points_np)


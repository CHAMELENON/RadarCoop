import argparse
from opencood.repk.cfgs.utils import str2bool


class DictToArgs:
    """
    A simple class to convert a dictionary to an object with dot notation access.
    """
    def __init__(self, dictionary):
        for key, value in dictionary.items():
            setattr(self, key, value)

def parse_pu1k_args():
    """
    Returns an object containing default arguments for PU1K training/testing,
    allowing access via dot notation (e.g., args.k).
    """
    args_dict = {
        # encoder
        'k': 16,  # neighbor number in encoder
        'encoder_dim': 32,  # input(output) feature dimension in each dense block
        'out_dim': 64,  # input(output) feature dimension in each dense block
        'encoder_bn': False,  # whether use batch normalization in encoder
        'global_mlp': True,  # whether use global_mlp in encoder

        # kernel points
        'conv_radius': 0.8,  # radius of kernel point convolution
        'neighbor_limits': 30,  # maximum number of points
        'kernel_radius': 0.3,  # radius of kernel point sphere
        'kernel_point_receptive_radius': 0.2,  # receptive field of kernel point convolution
        'num_kernel_points': 15,  # number of kernel points in kernel point representation
        'in_dim': 64,  # input feature dimension of REM & KGM
        'kp_dim': 64,  # feature dimension in REM & KGM
        'is_kp_bn': False,  # whether use batch normalization in kpconv
        'is_kp_bias': False,  # whether use bias in kpconv
        'rigid_scale': 0.625,  # radius of kernel point sphere
        'query_scale': 1.0,  # radius of kernel point sphere
        'up_rate': 4,  # upsampling rate
        'simple': False,  # whether use simple decoder

        # cross-attention
        'head_num': 4,  # head number of attention
        'trans_num': 3,  # number of attention blocks
        'trans_dim': 128,  # dim of attention
        'is_attn_bn': False,  # whether use batch normalization in attention

        # output
        'out_path': './output/pu1k',  # the checkpoint and log save path

        # test
        'patch_rate': 3,  # used for patch generation
        'r': 12,  # upsampling rate
        'o': False,  # whether use original model (default is False for store_true action)
        'flexible': False,  # arbitrary scale? (default is False for store_true action)
        'input_dir': './data/PU1K/test/input_2048/input_2048/',  # path to folder of input point clouds
        'gt_dir': './data/PU1K/test/input_2048/gt_8192/',  # path to folder of gt point clouds
        'save_dir': './result',  # save upsampled point cloud and results
        'ckpt': './pretrain/pu1k_best.pth',  # checkpoints
    }
    
    # Convert the dictionary to an object with dot access
    return DictToArgs(args_dict)
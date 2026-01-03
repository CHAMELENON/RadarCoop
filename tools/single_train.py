# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>, Yue Hu <18671129361@sjtu.edu.cn>
# License: TDG-Attribution-NonCommercial-NoDistrib

import argparse
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
root_path = os.path.abspath(__file__)
root_path = '/'.join(root_path.split('/')[:-3])
sys.path.append(root_path)

import torch
from torch.utils.data import DataLoader

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils
from opencood.data_utils.datasets import build_dataset


def train_parser():
    parser = argparse.ArgumentParser(description="Debug: forward pass only")
    parser.add_argument("--hypes_yaml", "-y", type=str, required=True,
                        help='Path to the hypes yaml file')
    parser.add_argument('--worker', default=0, type=int, help='Number of workers for dataloader')
    parser.add_argument('--model_dir', default='',help='Continued training path')
    opt = parser.parse_args()
    return opt


def main():
    opt = train_parser()
    hypes = yaml_utils.load_yaml(opt.hypes_yaml, opt)

    opencood_train_dataset = build_dataset(hypes, visualize=False, train=True)

    train_loader = DataLoader(opencood_train_dataset,
                              batch_size=hypes['train_params']['batch_size'],
                              num_workers=opt.worker,
                              collate_fn=opencood_train_dataset.collate_batch_train,
                              shuffle=True,
                              pin_memory=False,
                              drop_last=True)

    model = train_utils.create_model(hypes)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = torch.device('cpu')
    model.to(device)

    criterion = train_utils.create_loss(hypes)

    model.train()

    for batch_data in train_loader:
        if 'scope' in hypes['name'] or 'how2comm' in hypes['name']:
            _batch_data = batch_data[0]
            batch_data = train_utils.to_device(batch_data, device)
            _batch_data = train_utils.to_device(_batch_data, device)

            output_dict = model(batch_data)
            final_loss = criterion(output_dict, _batch_data['ego'])
        else:
            batch_data = train_utils.to_device(batch_data, device)
            batch_data['ego']['epoch'] = 0  # mock epoch
            output_dict = model(batch_data['ego'])
            final_loss = criterion(output_dict, batch_data['ego'])
        break

    print(f"loss is {final_loss.item()}")
    print('-----------------------------------end-------------------------------------')

if __name__ == '__main__':
    main()
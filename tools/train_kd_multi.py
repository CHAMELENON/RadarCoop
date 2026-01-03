import argparse
import os
import statistics
os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1"
import sys
root_path = os.path.abspath(__file__)
root_path = '/'.join(root_path.split('/')[:-3])
sys.path.append(root_path)
import torch.distributed as dist
import math

import torch
from torch.utils.data import DataLoader, DistributedSampler
from tensorboardX import SummaryWriter

import importlib
import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils
from opencood.data_utils.datasets import build_dataset

from icecream import ic
from tqdm import tqdm


def train_parser():
    parser = argparse.ArgumentParser(description="synthetic data generation")
    parser.add_argument("--hypes_yaml", "-y", type=str, required=True,
                        help='data generation yaml file needed ')
    parser.add_argument('--model_dir', default='',
                        help='Continued training path')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')
    parser.add_argument('--fusion_method', '-f', default="intermediate",
                        help='passed to inference.')
    parser.add_argument('--rank', default=0, type=int)
    parser.add_argument('--tag', default='default')
    parser.add_argument('--worker', default=16, type=int)
    parser.add_argument('--gpu', default=None, type=int, help='local rank for distributed training')
    parser.add_argument('--world_size', default=1, type=int)
    opt = parser.parse_args()
    return opt


def main():
    opt = train_parser()
    # 获取 torchrun 传递的 local_rank
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # Distributed initialization
    if 'WORLD_SIZE' in os.environ:
        opt.world_size = int(os.environ['WORLD_SIZE'])
    distributed = opt.world_size > 1

    if distributed:
        dist.init_process_group(backend='nccl', init_method=opt.dist_url)
        opt.rank = dist.get_rank()
        opt.gpu = local_rank  # 用 local_rank 作为 gpu id
    hypes = yaml_utils.load_yaml(opt.hypes_yaml, opt)
    hypes['tag'] = opt.tag

    print('Dataset Building')
    opencood_train_dataset = build_dataset(hypes, visualize=False, train=True)
    opencood_validate_dataset = build_dataset(hypes,
                                              visualize=False,
                                              train=False)
    if distributed:
        sampler_train = DistributedSampler(opencood_train_dataset)
        sampler_val = DistributedSampler(opencood_validate_dataset,
                                         shuffle=False)

        batch_sampler_train = torch.utils.data.BatchSampler(
            sampler_train, hypes['train_params']['batch_size'], drop_last=True)
        
        train_loader = DataLoader(opencood_train_dataset,
                                  batch_sampler=batch_sampler_train,
                                  num_workers=opt.worker,
                                  timeout = 1800,
                                  collate_fn=opencood_train_dataset.collate_batch_train,
                                shuffle=False,
                                pin_memory=True,
                                prefetch_factor=1)
        val_loader = DataLoader(opencood_validate_dataset,
                                sampler=sampler_val,
                                num_workers=opt.worker,
                                collate_fn=opencood_train_dataset.collate_batch_train,
                                timeout = 1800,
                                shuffle=False,
                                pin_memory=True,
                                prefetch_factor=1)
    else:
        train_loader = DataLoader(opencood_train_dataset,
                                batch_size=hypes['train_params']['batch_size'],
                                num_workers=opt.worker,
                                collate_fn=opencood_train_dataset.collate_batch_train,
                                shuffle=True,
                                pin_memory=True,
                                drop_last=True,
                                prefetch_factor=4
                                )
        val_loader = DataLoader(opencood_validate_dataset,
                                batch_size=hypes['train_params']['batch_size'],
                                num_workers=opt.worker,
                                collate_fn=opencood_train_dataset.collate_batch_train,
                                shuffle=True,
                                pin_memory=True,
                                drop_last=True,
                                prefetch_factor=4
                                )

    print('Creating Model')
    model = train_utils.create_model(hypes)
    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameter: %d" % (total))
    # print("Number of parameter: %.2fM" % (total/1e6))
    model.to(device)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            find_unused_parameters=True  # 关键参数
        )
        model_without_ddp = model.module
    else:
        model_without_ddp = model

    # define the loss
    criterion = train_utils.create_loss(hypes)

    # optimizer setup
    optimizer = train_utils.setup_optimizer(hypes, model)
    # lr scheduler setup

    # record lowest validation loss checkpoint.
    lowest_val_loss = 1e5
    lowest_val_epoch = -1
    
    # if we want to train from last checkpoint.
    if opt.model_dir:
        saved_path = opt.model_dir
        init_epoch, model = train_utils.load_saved_model_multi(saved_path, model)
        lowest_val_epoch = init_epoch
        scheduler = train_utils.setup_lr_schedular(hypes, optimizer, init_epoch=init_epoch, n_iter_per_epoch=len(train_loader))

    else:
        init_epoch = 0
        # if we train the model from scratch, we need to create a folder
        # to save the model,
        saved_path = train_utils.setup_train(hypes)
        scheduler = train_utils.setup_lr_schedular(hypes, optimizer, n_iter_per_epoch=len(train_loader))

    # record training
    writer = SummaryWriter(saved_path)

    print('Training start')
    epoches = hypes['train_params']['epoches']
    supervise_single_flag = True if 'supervise_single' in hypes['train_params'] and hypes['train_params']['supervise_single'] else False

    ############ For DiscoNet ##############
    if "kd_flag" in hypes.keys():
        kd_flag = True
        teacher_model_name = hypes['kd_flag']['teacher_model'] # point_pillar_disconet_teacher
        teacher_model_config = hypes['kd_flag']['teacher_model_config']
        hypes_kd = yaml_utils.load_yaml(teacher_model_config)
        teacher_checkpoint_path = hypes['kd_flag']['teacher_path']

        # import the model
        model_filename = "opencood.models." + teacher_model_name
        model_lib = importlib.import_module(model_filename)
        teacher_model_class = None
        target_model_name = teacher_model_name.replace('_', '')

        for name, cls in model_lib.__dict__.items():
            if name.lower() == target_model_name.lower():
                teacher_model_class = cls
        
        teacher_model_config = hypes_kd['model']['args']


        teacher_model = teacher_model_class(teacher_model_config)
        teacher_model.load_state_dict(torch.load(teacher_checkpoint_path), strict=False)
        
        for p in teacher_model.parameters():
            p.requires_grad_(False)

        if torch.cuda.is_available():
                teacher_model.to(device)

        teacher_model.eval()
    else:
        kd_flag = False
    ########################################

    for epoch in range(init_epoch, max(epoches, init_epoch)):
        if distributed and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        for param_group in optimizer.param_groups:
            print('learning rate %f' % param_group["lr"])
        # 训练进度条
        for i, batch_data in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} [Train]")):

            if batch_data is None:
                continue
            model.train()
            teacher_model.eval()
            model.zero_grad()
            optimizer.zero_grad()
            batch_data = train_utils.to_device(batch_data, device)

            batch_data['ego']['epoch'] = epoch
            ouput_dict = model(batch_data['ego'])

            if kd_flag:
                with torch.no_grad():
                    teacher_output_dict = teacher_model(batch_data['ego'])
                ouput_dict.update({'teacher_output_dict':teacher_output_dict})
 
            final_loss = criterion(ouput_dict, batch_data['ego'])
            criterion.logging(epoch, i, len(train_loader), writer)

            if not distributed or opt.rank == 0:
                with open(os.path.join(saved_path, 'train_loss.txt'), 'a+') as f:
                    msg = 'Epoch[{}], iter[{}/{}], loss[{}]. \n'.format(epoch, i, len(train_loader), final_loss)
                    f.write(msg)

            final_loss.backward()
            optimizer.step()
        
        if epoch % hypes['train_params']['eval_freq'] == 0:
            valid_ave_loss = []
            with torch.no_grad():
                for i, batch_data in enumerate(tqdm(val_loader, desc=f"Epoch {epoch} [Val]")):
                    if batch_data is None:
                        continue
                    model.eval()

                    batch_data = train_utils.to_device(batch_data, device)
                    batch_data['ego']['epoch'] = epoch
                    ouput_dict = model(batch_data['ego'])

                    if kd_flag:
                        with torch.no_grad():
                            teacher_output_dict = teacher_model(batch_data['ego'])
                        ouput_dict.update({'teacher_output_dict':teacher_output_dict})

                    final_loss = criterion(ouput_dict, batch_data['ego'])
                    if not math.isnan(final_loss.item()):
                        valid_ave_loss.append(final_loss.item())
            valid_ave_loss = statistics.mean(valid_ave_loss)

            print("valid_ave_loss: ", valid_ave_loss)
            print('At epoch %d, the validation loss is %f' % (epoch, valid_ave_loss))
            writer.add_scalar('Validate_Loss', valid_ave_loss, epoch)

            with open(os.path.join(saved_path, 'validation_loss.txt'), 'a+') as f:
                msg = 'Epoch[{}], loss[{}]. \n'.format(epoch, valid_ave_loss)
                f.write(msg)
            


        if epoch % hypes['train_params']['save_freq'] == 0:
            torch.save(model.state_dict(), os.path.join(saved_path, 'net_epoch%d.pth' % (epoch + 1)))
        scheduler.step(epoch)

    print('Training Finished, checkpoints saved to %s' % saved_path)
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()

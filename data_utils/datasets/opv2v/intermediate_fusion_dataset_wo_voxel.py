# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib

# load radar data - Jinlong Wang 2024-09-01

"""
Dataset class for intermediate fusion
"""
import random
import math
import warnings
from collections import OrderedDict

import numpy as np
import torch
import random
import opencood.data_utils.datasets
import opencood.data_utils.post_processor as post_processor
from opencood.utils import box_utils
from opencood.data_utils.datasets.opv2v import basedataset
from opencood.data_utils.pre_processor import build_preprocessor
from opencood.utils.pcd_utils import \
    mask_points_by_range, mask_ego_points, shuffle_points, \
    downsample_lidar_minimum
from opencood.utils.transformation_utils import x1_to_x2

from opencood.pcdet_utils.roiaware_pool3d.roiaware_pool3d_utils \
            import points_in_boxes_cpu

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import opencood.visualization.simple_plot3d.canvas_3d as canvas_3d
import opencood.visualization.simple_plot3d.canvas_bev as canvas_bev

class IntermediateFusionDatasetwoVoxel(basedataset.BaseDataset):
    """
    This class is for intermediate fusion where each vehicle transmit the
    deep features to ego.
    """
    def __init__(self, params, visualize, train=True):
        super(IntermediateFusionDatasetwoVoxel, self). \
            __init__(params, visualize, train)

        # if project first, cav's lidar will first be projected to
        # the ego's coordinate frame. otherwise, the feature will be
        # projected instead.
        self.proj_first = True

        self.use_Radar = True
        self.use_Lidar = True
        self.use_DeLidar = False
        if 'fov' in params:
            self.fov = params['fov']
        if 'use_DeLidar' in params:
            self.use_DeLidar = params['use_DeLidar']
            
        self.training = train

        self.fov = True # OpenCOOD is True
        if 'fov' in params:
            self.fov = params['fov']

        if 'use_modality' in params['model']['args']:
            if params['model']['args']['use_modality'] == 'processed_radar':
                self.use_Lidar = False
            if params['model']['args']['use_modality'] == 'processed_lidar':
                self.use_Radar = False  

        if 'proj_first' in params['fusion']['args']:
            self.proj_first = params['fusion']['args']['proj_first']
        # self.proj_first = False
        print('proj_first: ', self.proj_first)

        # whether there is a time delay between the time that cav project
        # lidar to ego and the ego receive the delivered feature
        self.cur_ego_pose_flag = True if 'cur_ego_pose_flag' not in \
            params['fusion']['args'] else \
            params['fusion']['args']['cur_ego_pose_flag']

        self.pre_processor = build_preprocessor(params['preprocess'],
                                                train)
        self.post_processor = post_processor.build_postprocessor(
            params['postprocess'],
            dataset='opv2v', 
            train=train)

    def __getitem__(self, idx):
        base_data_dict, _, _ = self.retrieve_base_data(idx, cur_ego_pose_flag=self.cur_ego_pose_flag)

        processed_data_dict = OrderedDict()
        processed_data_dict['ego'] = {}

        ego_id = -1
        ego_lidar_pose = []

        # first find the ego vehicle's lidar pose
        for cav_id, cav_content in base_data_dict.items():
            if cav_content['ego']:
                ego_id = cav_id
                ego_params = cav_content['params']
                ego_lidar_pose = cav_content['params']['lidar_pose']
                break
        assert cav_id == list(base_data_dict.keys())[
            0], "The first element in the OrderedDict must be ego"
        assert ego_id != -1
        assert len(ego_lidar_pose) > 0

        pairwise_t_matrix = \
            self.get_pairwise_transformation(base_data_dict,
                                             self.max_cav)

        # processed_features = []
        object_stack = []
        object_id_stack = []

        object_id_stack_exten  = []
        processed_de_lidar_features = []
        velocity = []
        time_delay = []
        infra = []
        spatial_correction_matrix = []

        if self.visualize:
            projected_lidar_stack = []

        lidar_pose = []
        ego_flag = []

        projected_lidar_stack = []
        projected_radar_stack = []
        sum1 = 0
        sum2 = 0

        # loop over all CAVs to process information
        for cav_id, selected_cav_base in base_data_dict.items():
            # check if the cav is within the communication range with ego
            distance = \
                math.sqrt((selected_cav_base['params']['lidar_pose'][0] -
                           ego_lidar_pose[0]) ** 2 + (
                                  selected_cav_base['params'][
                                      'lidar_pose'][1] - ego_lidar_pose[
                                      1]) ** 2)
            if distance > opencood.data_utils.datasets.COM_RANGE:
                continue

            selected_cav_processed = self.get_item_single_car(
                selected_cav_base,
                ego_lidar_pose,
                ego_params)

            object_stack.append(selected_cav_processed['object_bbx_center'])
            # object_id_stack += selected_cav_processed['object_ids']
            object_id_stack.append(selected_cav_processed['object_ids'])
            
            sum1+=len(selected_cav_processed['object_ids'])
            sum2+=len(selected_cav_processed['object_bbx_center'])
            object_id_stack_exten += selected_cav_processed['object_ids']

            velocity.append(selected_cav_processed['velocity'])
            time_delay.append(float(selected_cav_base['time_delay']))

            spatial_correction_matrix.append(
                selected_cav_base['params']['spatial_correction_matrix'])
            infra.append(1 if int(cav_id) < 0 else 0)

            lidar_pose.append(selected_cav_base['params']['lidar_pose'])
            if ego_id == cav_id:
                ego_flag.append(True)
            else:
                ego_flag.append(False)

            projected_lidar_stack.append(
                    selected_cav_processed['projected_lidar'])
            projected_radar_stack.append(
                    selected_cav_processed['projected_radar'])
            
        cav_num = len(projected_lidar_stack)
        # Filter empty boxes
        object_stack_filtered = []
        object_id_stack_filtered = []
        empty_mask_num = 0
        
        if self.fov:
            for boxes, object_id, points, r_points in zip(object_stack, object_id_stack, projected_lidar_stack, projected_radar_stack):
                if self.use_Lidar and self.use_Radar:
                    # #use cached points in boxes to save time 
                    # if cached_path is not None and os.path.exists(cached_path):
                    #     cached_file = os.path.join(cached_path, base_data_dict[ego_id]['params']['scenario'] + base_data_dict[ego_id]['params']['timestamp'] + '.npy')
                    # if not os.path.exists(cached_path):
                    point_indices = points_in_boxes_cpu(points[:, :3], boxes[:,
                                                                [0, 1, 2, 5, 4,
                                                                    3, 6]])
                    r_point_indices = points_in_boxes_cpu(r_points[:, :3], boxes[:,
                                                                    [0, 1, 2, 5, 4,
                                                                        3, 6]])
                                                    
                    cur_mask = point_indices.sum(axis=1) > 0
                    cur_r_mask = r_point_indices.sum(axis=1) > 0
                    if  cur_mask.sum() > 0 or  cur_r_mask.sum() > 0:
                        all_mask = cur_mask | cur_r_mask
                        empty_mask_num += (~all_mask).sum()
                        object_stack_filtered.append(boxes[all_mask])                     
                        object_id_stack_filtered.extend(np.array(object_id)[all_mask])
                elif self.use_Lidar:
                    point_indices = points_in_boxes_cpu(points[:, :3], boxes[:,
                                                                [0, 1, 2, 5, 4,
                                                                    3, 6]])
                    cur_mask = point_indices.sum(axis=1) > 0
                    if  cur_mask.sum() > 0:
                        empty_mask_num += (~cur_mask).sum()
                        object_stack_filtered.append(boxes[cur_mask])
                        object_id_stack_filtered.extend(np.array(object_id)[cur_mask])
                elif self.use_Radar:
                    point_indices = points_in_boxes_cpu(r_points[:, :3], boxes[:,
                                                                [0, 1, 2, 5, 4,
                                                                    3, 6]])
                    cur_mask = point_indices.sum(axis=1) > 0
                    # print('cur_mask', cur_mask)
                    # print("object_id", object_id)
                    if  cur_mask.sum() > 0 :
                        empty_mask_num += (~cur_mask).sum()
                        object_stack_filtered.append(boxes[cur_mask])
                        object_id_stack_filtered.extend(np.array(object_id)[cur_mask])

            object_id_stack = object_id_stack_filtered
            object_stack = object_stack_filtered
        else:
            object_id_stack = object_id_stack_exten

        # exclude all repetitive objects
        unique_indices = \
            [object_id_stack.index(x) for x in set(object_id_stack)]
        
        if self.training and len(object_stack) == 0:
            new_index = np.random.randint(self.__len__())
            #base_data_dict[ego_id]['params']['scenario'] + base_data_dict[ego_id]['params']['timestamp'] + '.npy')
            return self.__getitem__(new_index)
        elif len(object_stack) == 0:
            object_stack = [np.zeros((1,7))]

        object_stack = np.vstack(object_stack)
        object_stack = object_stack[unique_indices]

        # make sure bounding boxes across all frames have the same number
        object_bbx_center = \
            np.zeros((self.params['postprocess']['max_num'], 7))
        mask = np.zeros(self.params['postprocess']['max_num'])
        object_bbx_center[:object_stack.shape[0], :] = object_stack
        mask[:object_stack.shape[0]] = 1

        if self.use_DeLidar:
            merged_de_lidar_feature_dict = self.merge_features_to_dict(processed_de_lidar_features)
        # generate the anchor boxes
        anchor_box = self.post_processor.generate_anchor_box()

        # generate targets label
        label_dict = \
            self.post_processor.generate_label(
                gt_box_center=object_bbx_center,
                anchors=anchor_box,
                mask=mask)

        # pad dv, dt, infra to max_cav
        velocity = velocity + (self.max_cav - len(velocity)) * [0.]
        time_delay = time_delay + (self.max_cav - len(time_delay)) * [0.]
        infra = infra + (self.max_cav - len(infra)) * [0.]
        spatial_correction_matrix = np.stack(spatial_correction_matrix)
        padding_eye = np.tile(np.eye(4)[None],(self.max_cav - len(
                                               spatial_correction_matrix),1,1))
        spatial_correction_matrix = np.concatenate([spatial_correction_matrix, padding_eye], axis=0)

        # 补充没有点的车辆
        # for i in range(len(projected_lidar_stack)):
        #     if len(projected_lidar_stack[i])==0:
        #         projected_lidar_stack[i]=np.array([[0,0,0,0]], dtype=np.float32)
        #     if len(projected_radar_stack[i])==0:
        #         projected_radar_stack[i]=np.array([[0,0,0,0]], dtype=np.float32)

        radar_dict = self.merge_point_cloud_to_dict(projected_radar_stack)
        lidar_dict = self.merge_point_cloud_to_dict(projected_lidar_stack)

        # 获取gt box 3d
        gt_box_3d = self.post_processor.generate_gt_bbx({'ego':{
            'object_bbx_center': torch.from_numpy(object_bbx_center),
            'object_bbx_mask': torch.from_numpy(mask),
            'object_ids': [object_id_stack[i] for i in unique_indices],
            'transformation_matrix' : torch.eye(4)
        }}).numpy()



        processed_data_dict['ego'].update(
            {'object_bbx_center': object_bbx_center,
             'object_bbx_mask': mask,
             'object_ids': [object_id_stack[i] for i in unique_indices],
             'anchor_box': anchor_box,
            #  'processed_lidar': merged_feature_dict,
             'projected_radar': radar_dict,
             'projected_lidar': lidar_dict,
             'gt_box_3d': gt_box_3d,
             'label_dict': label_dict,
             'cav_num': cav_num,
             'velocity': velocity,
             'time_delay': time_delay,
             'infra': infra,
             'spatial_correction_matrix': spatial_correction_matrix,
             'pairwise_t_matrix': pairwise_t_matrix,
             'lidar_pose': lidar_pose,
             'ego_flag': ego_flag
        })

        if self.visualize:
            processed_data_dict['ego'].update({'origin_lidar':
                np.vstack(
                    projected_lidar_stack)})
            processed_data_dict['ego'].update({'orgin_radar': np.vstack(projected_radar_stack)})
        return processed_data_dict
    
    def extract_point_cloud_in_bbx(self, data_dict):

        batch = len(data_dict['ego']['record_len'])
        record_len = data_dict['ego']['record_len']

        lidar_tensor = data_dict['ego']['projected_lidar']

        idx=0
        lidar_bbx_list = []
        for i in range(batch):
            object_bbx_center = data_dict['ego']['object_bbx_center'][i,:]
            object_bbx_mask = data_dict['ego']['object_bbx_mask'][i,:]
            gt_tensor = object_bbx_center[object_bbx_mask == 1]
            # object_bbx_center = data_dict['ego']['object_bbx_center'][i,:].unsqueeze(0)
            # object_bbx_mask = data_dict['ego']['object_bbx_mask'][i,:].unsqueeze(0)
            # object_ids = data_dict['ego']['object_ids'][i]
            # gt_box3d = self.post_processor.generate_gt_bbx({'ego' :{
            #     'object_bbx_center': object_bbx_center,
            #     'object_bbx_mask': object_bbx_mask,
            #     'object_ids': object_ids,
            #     'transformation_matrix' : torch.eye(4).float()}
            # })
            mask = (lidar_tensor[:, -1] >= idx) & (lidar_tensor[:, -1] < idx + record_len[i])
            lidar_batch = lidar_tensor[mask]
            point_indices = points_in_boxes_cpu(lidar_batch[:,:3], gt_tensor)
            mask = point_indices.sum(axis=0) > 0
            lidar_bbx = lidar_batch[mask] # 利用bool提取在框内的点云
            lidar_bbx_list.append(lidar_bbx)

            idx+=record_len[i]
        
        lidar_bbx = torch.cat(lidar_bbx_list,dim=0)
        
        return lidar_bbx
    
    
    def mask_ego_fov_flag(self, selected_cav_base, lidar, ego_params):
        """
        Args:
            lidar: lidar point clouds in ego lidar pose 
            ego_params : epo params
        Returns:
            mask of fov lidar point clouds <<in ego coords>>
        """
        xyz = lidar[:,:3]
        
        xyz_hom = np.concatenate(
            [xyz, np.ones((xyz.shape[0], 1), dtype=np.float32)], axis=1)
        
        # print(ego_params['camera0'])
        intrinsic = np.array(ego_params['camera0']['intrinsic'])
        # img_shape = selected_cav_base['camera0'].shape
        # 如果selected_cav_base['camera0']是图像对象，使用size获取图像尺寸
        img_size = selected_cav_base['camera0'].size  # 返回 (宽度, 高度)
        img_shape = (img_size[1], img_size[0])  # 转换为 (高度, 宽度)
        ext_matrix = ego_params['c2e_transformation_matrix']
        ext_matrix = np.linalg.inv(ext_matrix)[:3,:4]
        img_pts = (intrinsic @ ext_matrix @ xyz_hom.T).T
        depth = img_pts[:, 2]
        uv = img_pts[:, :2] / depth[:, None]

        val_flag_1 = np.logical_and(uv[:, 0] >= 0, uv[:, 0] < img_shape[1])
        val_flag_2 = np.logical_and(uv[:, 1] >= 0, uv[:, 1] < img_shape[0])
        val_flag_merge = np.logical_and(val_flag_1, val_flag_2)
        pts_valid_flag = np.logical_and(depth > 0, val_flag_merge)
        return lidar[pts_valid_flag]

    def get_item_single_car(self, selected_cav_base, ego_pose, ego_params):
        selected_cav_processed = {}

        # calculate the transformation matrix
        transformation_matrix = \
            selected_cav_base['params']['transformation_matrix']

        # retrieve objects under ego coordinates
        object_bbx_center, object_bbx_mask, object_ids = \
            self.post_processor.generate_object_center([selected_cav_base],
                                                       ego_pose)

        # filter lidar
        lidar_np = selected_cav_base['lidar_np']
        lidar_np = shuffle_points(lidar_np)
        lidar_np = mask_points_by_range(lidar_np,
                                        self.params['preprocess'][
                                            'cav_lidar_range'])
        lidar_np = mask_ego_points(lidar_np)
        # project the lidar to ego space
        if self.proj_first:
            lidar_np[:, :3] = \
                box_utils.project_points_by_matrix_torch(lidar_np[:, :3],
                                                         transformation_matrix)

        if self.fov:
            lidar_np = self.mask_ego_fov_flag(selected_cav_base, lidar_np, ego_params)

        radar_np = selected_cav_base['radar_np']
        radar_np = shuffle_points(radar_np)
        # remove points that hit itself
        radar_np = mask_ego_points(radar_np)
        # project the radar to ego space
        radar_np[:, :3] = \
            box_utils.project_points_by_matrix_torch(radar_np[:, :3],
                                                     transformation_matrix)
        radar_np = mask_points_by_range(radar_np,
                                        self.params['preprocess'][
                                            'cav_lidar_range'])
        if self.fov:
            radar_np = self.mask_ego_fov_flag(selected_cav_base, radar_np, ego_params)

        velocity = selected_cav_base['params']['ego_speed'] / 30

        selected_cav_processed.update({
            'object_bbx_center': object_bbx_center[object_bbx_mask == 1],
            'object_ids': object_ids,
            'projected_lidar': lidar_np,
            'projected_radar': radar_np,
            'velocity': velocity
        })

        return selected_cav_processed

    @staticmethod
    def merge_point_cloud_to_dict(point_cloud_list):

        N=sum([x.shape[0] for x in point_cloud_list])
        merged_tensor = np.zeros((N, point_cloud_list[0].shape[1]+1), dtype=point_cloud_list[0].dtype)
        for i in range(len(point_cloud_list)):
            start_idx = sum([point_cloud_list[j].shape[0] for j in range(i)])
            end_idx = start_idx + point_cloud_list[i].shape[0]
            merged_tensor[start_idx:end_idx, :point_cloud_list[i].shape[1]] = point_cloud_list[i]
            merged_tensor[start_idx:end_idx, -1] = i  # add an extra dimension to indicate cav id
        return merged_tensor

    def collate_batch_train(self, batch):
        output_dict = {'ego': {}}
        object_bbx_center = []
        object_bbx_mask = []
        object_ids = []
        lidar_list = []
        radar_list = []
        gt_box_3d_list = []
        record_len = []
        label_dict_list = []
        velocity = []
        time_delay = []
        infra = []
        projected_lidar = []
        projected_radar = []
        pairwise_t_matrix_list = []
        spatial_correction_matrix_list = []
        lidar_poses = []
        ego_flag = []

        if self.visualize:
            origin_lidar = []
            origin_radar = []

        for i in range(len(batch)):
            ego_dict = batch[i]['ego']
            object_bbx_center.append(ego_dict['object_bbx_center'])
            object_bbx_mask.append(ego_dict['object_bbx_mask'])
            object_ids.append(ego_dict['object_ids'])
            lidar_list.append(ego_dict['projected_lidar'])
            radar_list.append(ego_dict['projected_radar'])
            record_len.append(ego_dict['cav_num'])
            gt_box_3d_list.append(ego_dict['gt_box_3d'])
            label_dict_list.append(ego_dict['label_dict'])
            pairwise_t_matrix_list.append(ego_dict['pairwise_t_matrix'])
            velocity.append(ego_dict['velocity'])
            time_delay.append(ego_dict['time_delay'])
            infra.append(ego_dict['infra'])
            spatial_correction_matrix_list.append(ego_dict['spatial_correction_matrix'])
            projected_lidar.append(ego_dict['projected_lidar'])
            projected_radar.append(ego_dict['projected_radar'])
            lidar_poses.append(ego_dict['lidar_pose'])
            ego_flag.append(ego_dict['ego_flag'])
            if self.visualize:
                origin_lidar.append(ego_dict['origin_lidar'])
                origin_radar.append(ego_dict['orgin_radar'])

        padded = [
            np.concatenate([gt_box_3d_list[i], np.ones(gt_box_3d_list[i].shape[:-1] + (1,)) * i], axis=-1)
            for i in range(len(gt_box_3d_list))
        ]

        # 2. 沿第一维拼接 + 转 torch
        boxes_3d = torch.from_numpy(np.concatenate(padded, axis=0))

        object_bbx_center = torch.from_numpy(np.array(object_bbx_center))
        object_bbx_mask = torch.from_numpy(np.array(object_bbx_mask))
  
        label_torch_dict = self.post_processor.collate_batch(label_dict_list)
        record_len = torch.from_numpy(np.array(record_len, dtype=int))

        for i in range(len(record_len)):
            lidar_list[i][:,-1]+=record_len[i-1].item() if i>0 else 0
            radar_list[i][:,-1]+=record_len[i-1].item() if i>0 else 0
        lidar_tensor = torch.from_numpy(np.vstack(lidar_list))
        radar_tensor = torch.from_numpy(np.vstack(radar_list))
        transformation_matrix_torch = torch.from_numpy(np.identity(4)).float()

        if lidar_tensor[:,-1].max().item() != sum(record_len)-1:
            print(1)
        output_dict['ego'].update({
            'object_bbx_center': object_bbx_center,
            'object_bbx_mask': object_bbx_mask,
            'projected_lidar': lidar_tensor,
            'projected_radar': radar_tensor,
            'boxes_3d': boxes_3d,
            'record_len': record_len,
            'label_dict': label_torch_dict,
            'object_ids': object_ids[0],
            'prior_encoding': None,
            'spatial_correction_matrix': spatial_correction_matrix_list,
            'pairwise_t_matrix': pairwise_t_matrix_list,
            'lidar_pose': lidar_poses,
            'train': self.training,
            'ego_flag': ego_flag,
            'transformation_matrix':transformation_matrix_torch
        })

        lidar_bbx = self.extract_point_cloud_in_bbx(output_dict)
        output_dict['ego'].update({'lidar_bbx': lidar_bbx})
        if self.visualize:
            origin_lidar = np.array(downsample_lidar_minimum(pcd_np_list=origin_lidar))
            origin_lidar = torch.from_numpy(origin_lidar)
            output_dict['ego'].update({'origin_lidar': origin_lidar})
            origin_radar = np.array(downsample_lidar_minimum(pcd_np_list=origin_radar))
            origin_radar = torch.from_numpy(origin_radar)
            output_dict['ego'].update({'origin_radar': origin_radar})

        return output_dict

    def collate_batch_test(self, batch):
        assert len(batch) <= 1, "Batch size 1 is required during testing!"
        output_dict = self.collate_batch_train(batch)

        # check if anchor box in the batch
        if batch[0]['ego']['anchor_box'] is not None:
            output_dict['ego'].update({'anchor_box':
                torch.from_numpy(np.array(
                    batch[0]['ego'][
                        'anchor_box']))})

        # save the transformation matrix (4, 4) to ego vehicle
        transformation_matrix_torch = \
            torch.from_numpy(np.identity(4)).float()
        output_dict['ego'].update({'transformation_matrix':
                                       transformation_matrix_torch})

        return output_dict

    def post_process(self, data_dict, output_dict):
        """
        Process the outputs of the model to 2D/3D bounding box.

        Parameters
        ----------
        data_dict : dict
            The dictionary containing the origin input data of model.

        output_dict :dict
            The dictionary containing the output of the model.

        Returns
        -------
        pred_box_tensor : torch.Tensor
            The tensor of prediction bounding box after NMS.
        gt_box_tensor : torch.Tensor
            The tensor of gt bounding box.
        """
        pred_box_tensor, pred_score = \
            self.post_processor.post_process(data_dict, output_dict)
        gt_box_tensor = self.post_processor.generate_gt_bbx(data_dict)

        return pred_box_tensor, pred_score, gt_box_tensor

    def get_pairwise_transformation(self, base_data_dict, max_cav):
        """
        Get pair-wise transformation matrix accross different agents.

        Parameters
        ----------
        base_data_dict : dict
            Key : cav id, item: transformation matrix to ego, lidar points.

        max_cav : int
            The maximum number of cav, default 5

        Return
        ------
        pairwise_t_matrix : np.array
            The pairwise transformation matrix across each cav.
            shape: (L, L, 4, 4)
        """
        pairwise_t_matrix = np.zeros((max_cav, max_cav, 4, 4))

        if self.proj_first:
            # if lidar projected to ego first, then the pairwise matrix
            # becomes identity
            pairwise_t_matrix[:, :] = np.identity(4)
        else:
            t_list = []

            # save all transformation matrix in a list in order first.
            for cav_id, cav_content in base_data_dict.items():
                t_list.append(cav_content['params']['transformation_matrix'])

            for i in range(len(t_list)):
                for j in range(len(t_list)):
                    # identity matrix to self
                    if i == j:
                        t_matrix = np.eye(4)
                        pairwise_t_matrix[i, j] = t_matrix
                        continue
                    # i->j: TiPi=TjPj, Tj^(-1)TiPi = Pj
                    t_matrix = np.dot(np.linalg.inv(t_list[j]), t_list[i])
                    pairwise_t_matrix[i, j] = t_matrix

        return pairwise_t_matrix

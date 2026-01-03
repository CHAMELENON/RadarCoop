import matplotlib.pyplot as plt
import numpy as np
import os
import time

def draw_bev_boxes(pred_box_tensor, gt_box_tensor, lidar_points, save_path="visualization", save_name=""):
    """
    pred_box_tensor: (N, 8, 3)  预测框
    gt_box_tensor: (M, 8, 3)    GT框
    lidar_points: (N, 4)        原始点云
    save_path: 图片保存路径
    """
    save_path=os.path.join(save_path, save_name)
    os.makedirs(save_path, exist_ok=True)
    plt.figure(figsize=(10, 10))
    # 绘制点云
    plt.scatter(lidar_points[:, 0], lidar_points[:, 1], s=0.1, c='gray', alpha=0.5)

    # 绘制GT框（红色）
    for box in gt_box_tensor:
        # 取底面四个点
        corners = box[[0, 1, 2, 3, 0], :2]
        plt.plot(corners[:, 0], corners[:, 1], c='green', linewidth=2, label='GT' if 'GT' not in plt.gca().get_legend_handles_labels()[1] else "")

    # 绘制预测框（绿色）
    for box in pred_box_tensor:
        corners = box[[0, 1, 2, 3, 0], :2]
        plt.plot(corners[:, 0], corners[:, 1], c='red', linewidth=1, linestyle='--', label='Pred' if 'Pred' not in plt.gca().get_legend_handles_labels()[1] else "")

    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.axis('equal')
    plt.legend()
    plt.title('BEV Detection Result')
    plt.tight_layout()
    save_name = save_path + f"/bev_{time.time()}.png"
    plt.savefig(save_name)
    plt.close()



def draw_bev_point(pred_box_tensor, gt_box_tensor, lidar_points, save_path="visualization", save_name=""):
    """
    pred_box_tensor: (N, 8, 3)  预测框
    gt_box_tensor: (M, 8, 3)    GT框
    lidar_points: (N, 4)        原始点云
    save_path: 图片保存路径
    """
    save_path=os.path.join(save_path, save_name)
    os.makedirs(save_path, exist_ok=True)
    plt.figure(figsize=(10, 10))
    # 绘制点云
    plt.scatter(lidar_points[:, 0], lidar_points[:, 1], s=3, c='gray', alpha=0.5)


    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.axis('equal')
    plt.legend()
    plt.title('BEV Detection Result')
    plt.tight_layout()
    save_name = save_path + f"/bev_{time.time()}.png"
    plt.savefig(save_name)
    plt.close()
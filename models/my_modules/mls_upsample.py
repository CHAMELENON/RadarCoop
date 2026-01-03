import numpy as np
from sklearn.neighbors import NearestNeighbors

def mls_upsample(points, target_num=6000, k=10, degree=2, seed=42,
                 input_save_path="point_cloud/input_save.txt", output_save_path="point_cloud/output_save.txt"):
    """
    使用移动最小二乘（MLS）对点云进行上采样，并可选地保存输入/输出为txt文件。

    参数:
        points (np.ndarray): 原始点云，形状为 (N, D)，D >= 3（前3列为xyz）
        target_num (int): 目标点数（上采样后的点数）
        k (int): 每个点拟合时使用的邻域点数
        degree (int): 多项式拟合阶数（1=线性，2=二次）
        seed (int): 随机种子
        input_save_path (str or None): 若提供，则将输入点云保存为txt
        output_save_path (str or None): 若提供，则将上采样结果保存为txt

    返回:
        np.ndarray: 上采样后的点云，形状为 (target_num, D)
    """
    original_points = points.copy()
    D = points.shape[1]
    additional_dim = D - 3 if D > 3 else 0
    if D > 3:
        xyz_points = points[:, :3]
    else:
        xyz_points = points

    # 保存输入点云（如果指定了路径）
    if input_save_path is not None:
        np.savetxt(input_save_path, original_points, fmt='%.6f')

    np.random.seed(seed)
    N = xyz_points.shape[0]
    if target_num <= N:
        result = original_points[:target_num]
        if output_save_path is not None:
            np.savetxt(output_save_path, result, fmt='%.6f')
        return result

    # 构建KNN搜索结构（仅使用xyz）
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(xyz_points)

    num_new = target_num - N
    indices = np.random.choice(N, size=num_new, replace=True)
    new_xyz = []

    for idx in indices:
        center = xyz_points[idx]
        _, neighbor_idx = nbrs.kneighbors(center.reshape(1, -1))
        neighbors = xyz_points[neighbor_idx[0]]  # (k, 3)

        local_pts = neighbors - center

        # PCA 估计法向
        cov = np.cov(local_pts.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        normal = eigvecs[:, 0]

        # 构建局部坐标系
        if abs(normal[0]) < 0.9:
            u = np.cross(normal, [1, 0, 0])
        else:
            u = np.cross(normal, [0, 1, 0])
        u = u / np.linalg.norm(u)
        v = np.cross(normal, u)
        R = np.vstack([u, v, normal]).T

        local_2d = local_pts @ R
        x, y = local_2d[:, 0], local_2d[:, 1]
        z = local_2d[:, 2]

        # 构建设计矩阵
        if degree == 1:
            A = np.column_stack([x, y, np.ones_like(x)])
        elif degree == 2:
            A = np.column_stack([x**2, y**2, x*y, x, y, np.ones_like(x)])
        else:
            raise ValueError("仅支持 degree=1 或 2")

        coeffs, _, _, _ = np.linalg.lstsq(A, z, rcond=None)

        x_new = np.random.uniform(x.min(), x.max())
        y_new = np.random.uniform(y.min(), y.max())

        if degree == 1:
            z_new = coeffs[0]*x_new + coeffs[1]*y_new + coeffs[2]
        else:
            z_new = (coeffs[0]*x_new**2 + coeffs[1]*y_new**2 +
                     coeffs[2]*x_new*y_new + coeffs[3]*x_new +
                     coeffs[4]*y_new + coeffs[5])

        local_new = np.array([x_new, y_new, z_new])
        world_new = center + local_new @ R.T
        new_xyz.append(world_new)

    new_xyz = np.array(new_xyz)  # (num_new, 3)
    upsampled_xyz = np.vstack([xyz_points, new_xyz])[:target_num]

    # 恢复额外维度（如有）
    if additional_dim > 0:
        # 对新点的额外维度填充0（或可选插值，此处简化为0）
        extra_zeros = np.zeros((upsampled_xyz.shape[0], additional_dim))
        upsampled_full = np.hstack([upsampled_xyz, extra_zeros])
    else:
        upsampled_full = upsampled_xyz

    # 保存输出点云（如果指定了路径）
    if output_save_path is not None:
        np.savetxt(output_save_path, upsampled_full, fmt='%.6f')

    return upsampled_full


if __name__ == "__main__":
    point_cloud = np.random.rand(100, 4)  # 示例点云
    mls_upsample(point_cloud)

# Pose Estimate 模块 - 重构版

完全独立的抓取位姿估计模块，无需外部依赖。

## 模块结构

```
pose_estimate/
├── __init__.py          # 模块接口
├── types.py             # 数据类型定义
├── cloud_from_mask.py   # mask → 点云生成
├── preprocess.py        # 点云预处理（降采样+SOR+聚类）
├── icp_pose.py          # ICP配准
├── pipeline.py          # 完整流水线
└── teach.py             # Teach修正
```

## 核心接口

### 1. 完整流水线

```python
from pose_estimate import estimate_grasp_pose_from_bbox

T_base_grasp = estimate_grasp_pose_from_bbox(
    mask=mask,                    # (H, W) uint8, BBOX区域为255
    depth=depth,                  # (H, W) float32, 单位：米
    intrinsics=intrinsics,        # CameraIntrinsics对象
    T_base_cam=T_BASE_CAM_MATRIX, # (4, 4) camera → base变换
    template_path=template_path,  # 模板PLY路径
    icp_voxel_size=0.005,        # ICP体素大小
    voxel_leaf_size=0.003,       # 预处理体素大小
    save_dir=save_dir,           # 中间文件保存（可选）
    enable_cluster=True,         # 是否提取最大簇
)
```

### 2. Teach修正

```python
from pose_estimate import apply_correction, save_correction

# Teach时：保存修正
T_correction = save_correction(
    T_base_grasp,        # ICP预测位姿
    T_base_tcp_taught,   # 用户示教位姿
    "correction.npy"     # 保存路径
)

# 运行时：应用修正
T_target_tcp = apply_correction(
    T_base_grasp,        # ICP预测位姿
    "correction.npy"     # 修正文件路径
)
```

### 3. 分步调用

```python
from pose_estimate import (
    mask_to_pointcloud,
    preprocess_cloud,
    load_template,
    estimate_grasp_pose_icp,
    CameraIntrinsics
)

# Step 1: 生成点云（相机系）
cloud_cam = mask_to_pointcloud(mask, depth, intrinsics)

# Step 2: 预处理
cloud_cam_processed = preprocess_cloud(cloud_cam, voxel_leaf_size=0.003)

# Step 3: 坐标变换 cam → base
ones = np.ones((cloud_cam_processed.shape[0], 1))
cloud_cam_homo = np.hstack([cloud_cam_processed, ones])
cloud_base = (T_base_cam @ cloud_cam_homo.T).T[:, :3]

# Step 4: 加载模板
template_cloud = load_template(Path("template.ply"))

# Step 5: ICP配准
T_base_grasp = estimate_grasp_pose_icp(cloud_base, template_cloud)
```

## 技术细节

### 点云预处理流程

```
原始点云 (N个点)
    ↓
体素降采样 (voxel_leaf_size=3mm)
    ↓
统计离群点去除 (SOR, nb_neighbors=20, std_ratio=2.0)
    ↓
DBSCAN聚类 (eps=9mm, min_points=5)
    ↓
提取最大簇
    ↓
预处理后点云 (M个点, M < N)
```

### ICP配准流程

```
场景点云 + 模板点云
    ↓
体素下采样 (icp_voxel_size=5mm)
    ↓
计算法线 (radius=10mm)
    ↓
计算FPFH特征 (radius=25mm)
    ↓
RANSAC全局配准 (distance_threshold=7.5mm)
    ↓
ICP精细配准 (Point-to-Plane)
    ↓
T_base_grasp (4x4变换矩阵)
```

### 坐标系变换

```
相机系点云 (mask_to_pointcloud输出)
    ↓
齐次坐标: [x, y, z, 1]
    ↓
T_base_cam @ [x, y, z, 1]^T
    ↓
base系点云 (ICP输入)
```

## 参数调优

### ICP参数

- `icp_voxel_size`：
  - **增大**：加速，降低精度（推荐：0.005 - 0.010）
  - **减小**：提高精度，减慢（推荐：0.003 - 0.005）

### 预处理参数

- `voxel_leaf_size`：
  - **增大**：点云更稀疏，加速（推荐：0.003 - 0.008）
  - **减小**：点云更密集，精度高（推荐：0.002 - 0.003）

- `enable_cluster`：
  - **True**：提取最大簇，去除离群点（推荐）
  - **False**：保留所有点，适用于单一物体场景

## 中间文件输出

当指定 `save_dir` 时，自动保存：

```
save_dir/
├── 01_cloud_initial.ply      # 原始点云（相机系）
├── 02_cloud_processed_cam.ply # 预处理后点云（相机系）
├── 02_cloud_base.ply         # 变换后点云（base系）
├── 03_icp_transform.npy      # ICP变换矩阵
├── 03_source_aligned.ply     # 配准后的场景点云
└── 03_template.ply           # 模板点云（参考）
```

用于可视化和调试：
```bash
# 在CloudCompare或MeshLab中打开
meshlab save_dir/03_source_aligned.ply save_dir/03_template.ply
```

## 依赖项

- numpy
- open3d
- rospy（仅用于日志）

## 与原pose_estimate的区别

| 特性 | 原版 | 重构版 |
|------|------|--------|
| 依赖 | 需要外部 `/home/jzai/code/manip_ws` | 完全独立 |
| 坐标系 | 需要 `T_base_flange` + `T_flange_cam` | 直接用 `T_base_cam` |
| ICP实现 | 封装复杂 | Open3D标准流程 |
| 接口 | 多个分散函数 | 统一 `estimate_grasp_pose_from_bbox` |
| 日志 | print混用 | 统一rospy.loginfo |

## 示例

完整示例见：
- `go2_grasp_node.py` - 实际抓取应用
- `sim_teach_interactive.py` - Teach流程

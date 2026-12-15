# 双目相机标定与 Ceres 鲁棒优化系统

Stereo Camera Calibration and Robust Optimization

## 1. 项目简介

基于 C++17、OpenCV、Eigen 和 Ceres Solver 实现双目相机标定、
立体校正、极线几何验证及鲁棒非线性优化。

使用 OpenCV 公开棋盘格图像数据集，构建完整的双目视觉
标定流程，并通过人工异常观测注入实验，对比普通最小二乘、
Huber 和 Cauchy 损失函数的抗异常观测能力。

## 2. 技术栈

- Ubuntu 24.04 LTS
- C++17
- OpenCV 4.6.0
- Eigen
- Ceres Solver
- CMake
- Python / NumPy / Matplotlib
- Git / GitHub

## 3. 技术路线

双目图像配对
→ 棋盘格角点检测
→ 备用检测器与角点编号修复
→ 左右相机独立内参标定
→ 固定内参求解双目外参
→ 本质矩阵与基础矩阵验证
→ 双目立体校正
→ 极线对齐误差评价
→ Ceres 自定义重投影残差
→ 外参与棋盘格位姿联合优化
→ 鲁棒损失函数对照实验

## 4. 核心功能

### 4.1 双目数据处理

- 批量读取13组双目棋盘格图像。
- 使用 SB 检测器和传统检测器构建备用检测机制。
- 基于向量点积检测角点排列方向异常。
- 对180度编号反转进行自动修复。
- 完成1404个角点观测的数据处理。

### 4.2 双目相机标定

- 分别求解左右相机内参与畸变系数。
- 使用 CALIB_FIX_INTRINSIC 固定相机内参。
- 求解双目旋转矩阵、平移向量及基线长度。
- 计算本质矩阵 E 和基础矩阵 F。
- 使用 Sampson RMS 评价极线几何一致性。

### 4.3 双目立体校正

- 使用 stereoRectify 求解校正矩阵。
- 使用 initUndistortRectifyMap 构建映射表。
- 使用 remap 完成图像重映射。
- 对702对对应角点进行垂直像素误差评价。

### 4.4 Ceres 非线性优化

- 自定义针孔相机投影模型。
- 实现五参数径向与切向畸变模型。
- 使用角轴向量表示三维旋转。
- 使用 solvePnP 初始化棋盘格位姿。
- 使用 AutoDiffCostFunction 实现自动求导。
- 固定相机内参，联合优化双目外参与棋盘格位姿。
- 验证自定义重投影模型与 OpenCV 的数值一致性。

### 4.5 鲁棒损失函数对照实验

- 从702个右相机角点观测中选取35个异常点。
- 对异常点施加25 px的人工位置扰动。
- 使用固定随机种子42保证实验可重复。
- 对比普通最小二乘、Huber Loss 和 Cauchy Loss。
- Huber 与 Cauchy 的尺度参数均设置为1 px。
- 使用统一的非加权误差评价不同优化结果。

## 5. 实验结果

### 5.1 双目标定结果

| 指标 | 实验结果 |
|---|---:|
| 双目图像组数 | 13 |
| 图像总数 | 26 |
| 角点检测成功率 | 100% |
| 角点观测数量 | 1404 |
| 角点编号修复 | 1组 |
| 左相机标定RMS | 0.229718 px |
| 右相机标定RMS | 0.235448 px |
| 双目标定RMS | 0.254797 px |
| Sampson RMS | 0.112841 px |
| 双目基线长度 | 3.315981 squares |

### 5.2 立体校正结果

| 指标 | 校正前 | 校正后 |
|---|---:|---:|
| 平均垂直误差 | 12.847869 px | 0.102902 px |
| 垂直误差RMSE | 13.103975 px | 0.153563 px |
| 最大垂直误差 | 23.117561 px | 1.020813 px |

对应角点的垂直坐标RMSE降低98.83%。

![Stereo Rectification](results/rectification/rectification_comparison.jpg)

### 5.3 Ceres 优化结果

| 指标 | 实验结果 |
|---|---:|
| OpenCV RMS | 0.254796501 px |
| Initial Ceres RMS | 0.281529471 px |
| Final Ceres RMS | 0.254796501 px |
| OpenCV基线长度 | 3.315981202 squares |
| Ceres基线长度 | 3.315980810 squares |

自定义重投影残差模型与OpenCV标定结果在当前输出精度下
达到一致。

### 5.4 鲁棒优化对照实验

| Method | Clean RMS (px) | Rotation Change (deg) | Translation Change (squares) |
|---|---:|---:|---:|
| Clean L2 | 0.254797 | 0.000000 | 0.000000416 |
| Outlier L2 | 1.228837 | 0.333795 | 0.041818 |
| Huber | 0.260780 | 0.015816 | 0.002106 |
| Cauchy | 0.256668 | 0.010337 | 0.001901 |

在本次人工异常观测实验中，相较于含异常点的普通最小二乘，
Cauchy 损失函数实现：

- 原始未污染观测的重投影RMS降低79.11%。
- 旋转偏移降低96.90%。
- 平移偏移降低95.45%。

### 原始观测重投影误差

![Clean RMS](results/robust/robust_clean_rms.png)

### 正常观测重投影误差

![Inlier RMS](results/robust/robust_inlier_rms.png)

### 旋转偏移对比

![Rotation](results/robust/robust_rotation.png)

### 平移偏移对比

![Translation](results/robust/robust_translation.png)

## 6. 工程结构

```text
stereo_calib/
├── CMakeLists.txt
├── main.cpp
├── calibrate_intrinsics.cpp
├── calibrate_stereo.cpp
├── verify_epipolar.cpp
├── rectify_stereo.cpp
├── evaluate_rectification.cpp
├── ceres_test.cpp
├── optimize_stereo.cpp
├── robust_stereo.cpp
├── plot_robust.py
├── README.md
└── results/
    ├── calibration/
    ├── rectification/
    └── robust/
```

## 7. 编译与运行

### 安装依赖

```bash
sudo apt update
sudo apt install build-essential cmake libopencv-dev \
    libeigen3-dev libceres-dev \
    python3-numpy python3-matplotlib wget
```

### 下载公开实验数据

```bash
mkdir -p data

for i in $(seq -w 1 14); do
    if [ "$i" != "10" ]; then
        for side in left right; do
            wget -nc -P data/ \
            "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/${side}${i}.jpg"
        done
    fi
done
```

### 编译

```bash
cmake -S . -B build-linux
cmake --build build-linux
```

### 执行完整实验

```bash
./build-linux/stereo_detect
./build-linux/calibrate_intrinsics
./build-linux/calibrate_stereo
./build-linux/verify_epipolar
./build-linux/rectify_stereo
./build-linux/evaluate_rectification
./build-linux/ceres_test
./build-linux/optimize_stereo
./build-linux/robust_stereo
python3 plot_robust.py
```

## 8. 数据来源

实验图像来源于 OpenCV 官方 samples/data 目录。

原始数据集：
https://github.com/opencv/opencv/tree/4.x/samples/data

## 9. 项目局限性

- 当前采用公开棋盘格数据集，尚未开展实体双目硬件实验。
- 棋盘格边长设为1，平移与基线采用棋盘格尺度。
- 极线误差与立体校正评价采用参与标定的图像。
- 立体校正误差通过角点坐标变换计算，
  未包含校正图像重新检测引入的误差。
- 鲁棒优化采用人工注入的异常观测。
- 尚未进行多随机种子、多异常比例及鲁棒核尺度敏感性实验。
- 外参偏移以原始标定结果为参考，并非真实外参误差。
- 尚未实现稠密视差计算及三维点云重建。

## 10. 后续研究方向

- 多传感器外参标定。
- 鲁棒非线性最小二乘优化。
- 双目视觉深度估计。
- RGB-D视觉SLAM。
- 机器人定位与导航。

# MemTorch Fashion-MNIST 演示项目

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-ee4c2c.svg)](https://pytorch.org/)
[![MemTorch](https://img.shields.io/badge/MemTorch-1.1.6+-green.svg)](https://github.com/MaxRCampbell/MemTorch)

基于 MemTorch 框架的忆阻神经网络 (MDNN) 实现，使用 Fashion-MNIST 数据集进行训练和推理演示。

---

## 目录

- [项目概述](#项目概述)
- [环境要求](#环境要求)
- [安装指南](#安装指南)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [核心概念](#核心概念)
- [配置说明](#配置说明)
- [性能优化](#性能优化)
- [故障排除](#故障排除)
- [参考资料](#参考资料)

---

## 项目概述

本项目演示了如何将一个标准的深度神经网络 (DNN) 转换为忆阻神经网络 (MDNN)，利用忆阻器交叉阵列进行模拟存算一体计算。

### 主要特性

- **完整训练流程**：使用 Fashion-MNIST 数据集训练 CNN
- **忆阻器转换**：自动将 PyTorch 模型转换为忆阻神经网络
- **物理级仿真**：支持 128×128 阵列分块映射
- **精度评估**：对比 DNN 与 MDNN 的推理准确率
- **详细文档**：包含 MemTorch 原理深度解析

### 网络架构

```
输入 (28×28×1)
    ↓
Conv1 (1→32, 3×3) → ReLU → Conv2 (32→32, 3×3) → ReLU → MaxPool
    ↓ (14×14×32)
Conv3 (32→64, 3×3) → ReLU → Conv4 (64→64, 3×3) → ReLU → MaxPool
    ↓ (7×7×64)
Conv5 (64→128, 3×3) → ReLU → MaxPool
    ↓ (3×3×128 = 1152)
FC1 (1152→512) → ReLU → FC2 (512→256) → ReLU → FC3 (256→10)
    ↓
Softmax 输出
```

---

## 环境要求

### 系统要求

- **操作系统**：Windows 10/11, Linux, macOS
- **Python**：3.8 或更高版本
- **内存**：建议 8GB+（模型转换时需要）
- **CUDA**：可选，用于 GPU 加速（MemTorch GPU 版本）

### 依赖包

| 包名 | 版本 | 说明 |
|------|------|------|
| torch | ≥1.9.0 | 深度学习框架 |
| torchvision | ≥0.10.0 | 图像数据集处理 |
| memtorch | 1.1.6 | 忆阻器仿真库 |
| numpy | ≥1.19.0 | 数值计算 |
| tqdm | ≥4.60.0 | 进度条显示 |

---

## 安装指南

### 1. 创建虚拟环境（推荐）

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/macOS
python -m venv .venv
source .venv/bin/activate
```

### 2. 安装依赖

```bash
# 基础依赖
pip install torch torchvision numpy tqdm matplotlib seaborn scikit-learn pandas
```

#### 安装 MemTorch（重要注意事项）

MemTorch 安装时需要注意 sklearn 版本兼容问题，请按以下步骤操作：

**Windows PowerShell:**
```powershell
# 1. 设置环境变量允许 sklearn 旧包安装
$env:SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL="True"

# 2. 安装 memtorch-cpu（必须使用 --no-build-isolation）
pip install memtorch-cpu --no-build-isolation
```

**Linux/macOS:**
```bash
# 1. 设置环境变量
export SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True

# 2. 安装 memtorch-cpu
pip install memtorch-cpu --no-build-isolation
```

**⚠️ 安装陷阱说明：**
- `--no-build-isolation` 参数必须添加，否则会出现编译错误
- `SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL` 环境变量必须设置，否则 pip 会阻止安装
- 不要直接使用 `pip install memtorch`，这会安装包含 CUDA 的版本，可能导致兼容性问题

**验证安装：**
```bash
python -c "import memtorch; print(memtorch.__version__)"
```

---

## 快速开始

### 训练 DNN 模型

```bash
python fashion_mnist_memtorch.py
```

程序将自动执行以下步骤：

1. **加载数据**：下载并预处理 Fashion-MNIST 数据集
2. **训练模型**：训练 20-50 个 epoch（可配置）
3. **保存模型**：保存最佳模型到 `trained_model.pt`
4. **转换 MDNN**：将模型转换为忆阻神经网络
5. **评估精度**：对比 DNN 与 MDNN 的测试准确率

### 仅测试已训练模型

```python
import torch
from fashion_mnist_memtorch import Net, load_fashion_mnist, test

# 加载数据
train_loader, test_loader = load_fashion_mnist(batch_size=256)

# 加载模型
model = Net()
model.load_state_dict(torch.load('trained_model.pt'))

# 测试
accuracy = test(model, test_loader)
print(f"测试准确率: {accuracy:.2f}%")
```

---

## 项目结构

```
memtorch_fashion_mnist/
├── fashion_mnist_memtorch.py  # 主程序：训练 + 转换 + 测试
├── memtorch_principles.md     # MemTorch 原理深度解析
├── README.md                  # 本文档
├── trained_model.pt           # 预训练模型（训练后生成）
├── Tutorial.ipynb             # MemTorch 官方教程（参考）
├── data/                      # Fashion-MNIST 数据集
│   ├── FashionMNIST/
│   │   ├── raw/
│   │   └── processed/
│   └── ...
└── .venv/                     # Python 虚拟环境
```

---

## 核心概念

### 1. 忆阻器交叉阵列 (Crossbar)

忆阻器阵列利用欧姆定律和基尔霍夫电流定律实现模拟 MAC 运算：

- **乘法**：$I_{ij} = V_i \times G_{ij}$（电压 × 电导 = 电流）
- **累加**：$I_{out,j} = \sum_i V_i \times G_{ij}$（同列电流汇聚）

### 2. DoubleColumn 方案

忆阻器电导只能为正，使用两个阵列表示正负权重：

```
正阵列 G⁺：存储 W 中的正值
负阵列 G⁻：存储 |W| 中的负值

实际计算：I_out = (V × G⁺) - (V × G⁻) = V × W
```

### 3. Tile 分块映射

大矩阵切分为 128×128 的小阵列块：

```
逻辑矩阵：1152×512
分块：⌈1152/128⌉ × ⌈512/128⌉ = 9 × 4 = 36 tiles
每 tile：128×128 物理忆阻器阵列
```

### 4. 层间数据流动

```
忆阻器阵列 (模拟 MAC)
    ↓
ADC 转换 (16bit)
    ↓
数字处理 (激活函数、池化)
    ↓
电压编码 (naive_scale)
    ↓
下一层忆阻器阵列
```

---

## 配置说明

### 训练参数

```python
# fashion_mnist_memtorch.py
epochs = 20          # 训练轮数
learning_rate = 1e-3 # Adam 学习率
step_lr = 5          # 学习率衰减间隔
batch_size = 256     # 批大小
```

### 忆阻器转换参数

```python
patched_model = patch_model(
    model,
    memristor_model=memtorch.bh.memristor.LinearIonDrift,
    memristor_model_params={'time_series_resolution': 1e-10},
    module_parameters_to_patch=[torch.nn.Linear],  # 只转换全连接层
    mapping_routine=naive_map,       # 权重映射方法
    transistor=True,                 # 1T1R 配置
    tile_shape=(128, 128),          # 阵列分块尺寸
    max_input_voltage=0.3,          # 最大输入电压
    scaling_routine=naive_scale,      # 输入缩放方法
    ADC_resolution=None,             # ADC 分辨率（None=无量化）
    ADC_overflow_rate=0.,
    quant_method='linear'            # 量化方法
)
```

### 参数详解

| 参数 | 类型 | 说明 |
|------|------|------|
| `memristor_model` | class | 忆阻器物理模型（LinearIonDrift/VTEAM等） |
| `module_parameters_to_patch` | list | 要转换的层类型（Conv2d/Linear） |
| `tile_shape` | tuple | 物理阵列尺寸，None 表示不分块 |
| `max_input_voltage` | float | 输入电压范围 [-V, +V]，控制信号幅度 |
| `ADC_resolution` | int/None | ADC 位数，None 表示理想模拟输出 |
| `transistor` | bool | True=1T1R（有晶体管），False=1R（纯忆阻器） |
| `scheme` | enum | DoubleColumn（双阵列）或 SingleColumn |

---

## 性能优化

### 1. 只转换全连接层

卷积层映射到忆阻器阵列利用率低（通常<40%），建议只转换全连接层：

```python
module_parameters_to_patch=[torch.nn.Linear]  # 只转换全连接层
```

### 2. 调整 Tile 尺寸

对于小型网络，可以减小块尺寸减少资源浪费：

```python
tile_shape=(64, 64)  # 更小的阵列块
```

### 3. 禁用 ADC 量化

如果不需要模拟 ADC 噪声，设为 None 提高速度：

```python
ADC_resolution=None  # 禁用 ADC 量化
```

### 4. 使用 tune 校准

转换后务必调用 tune 校准输出分布：

```python
patched_model.tune_()  # 自动校准各层输出
```

---

## 故障排除

### 常见问题

#### 1. 内存不足

**症状**：`RuntimeError: CUDA out of memory` 或系统卡顿

**解决**：
```python
# 减小批大小
batch_size = 64  # 原为 256

# 减小 tile 尺寸
tile_shape=(64, 64)  # 原为 (128, 128)

# 只转换最后一层
module_parameters_to_patch=[torch.nn.Linear]
```

#### 2. 转换后精度下降严重

**症状**：MDNN 准确率远低于 DNN

**解决**：
- 确保调用 `patched_model.tune_()` 校准
- 增加训练 epoch 获得更稳定的权重
- 调整 `max_input_voltage`（尝试 0.1~1.0）

#### 3. 转换速度太慢

**症状**：`convert_to_mdnn` 耗时过长

**解决**：
- 使用 CPU 版本 MemTorch 通常更快（小模型）
- 减少要转换的层数
- 禁用编程仿真 `programming_routine=None`

#### 4. 找不到数据集

**症状**：`FileNotFoundError: Dataset not found`

**解决**：
```python
# 首次运行设置 download=True
datasets.FashionMNIST(root='./data', train=True, download=True)
```

---

## 实验结果参考

### 典型配置性能

| 配置 | DNN 准确率 | MDNN 准确率 | 转换时间 |
|------|------------|-------------|----------|
| 仅 Linear, tile=128, ADC=None | 89-91% | 87-90% | ~5min |
| Conv+Linear, tile=128, ADC=16 | 89-91% | 85-88% | ~15min |
| 仅 Linear, tile=64, ADC=None | 89-91% | 88-90% | ~3min |

*结果因硬件和随机种子而异*

---

## 参考资料

### 文档
- [MemTorch 原理深度解析](./memtorch_principles.md) - 详细的物理原理说明
- [MemTorch GitHub](https://github.com/MaxRCampbell/MemTorch) - 官方仓库
- [MemTorch 文档](https://memtorch.readthedocs.io/) - 官方文档

### 论文
- Hu, M., et al. (2016). "Dot-product engine for neuromorphic computing." *Nature Electronics*.
- Ielmini, D., & Wong, H. S. P. (2018). "In-memory computing with resistive switching devices." *Nature Electronics*.

### 数据集
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) - Zalando Research

---

## 许可证

本项目仅供学习和研究使用。

---

## 作者

基于 MemTorch 框架和 Fashion-MNIST 数据集构建。

如有问题或建议，欢迎提交 Issue。

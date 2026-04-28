"""
MemTorch Fashion-MNIST 训练与转换脚本
基于 Tutorial.ipynb 简化版 - 移除非理想性分析，使用 Fashion-MNIST 数据集
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import copy
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import memtorch
from memtorch.mn.Module import patch_model
from memtorch.map.Input import naive_scale
from memtorch.map.Parameter import naive_map

# 尝试导入 medmnist（可选依赖）
try:
    import medmnist
    from medmnist import INFO, Evaluator
    MEDMNIST_AVAILABLE = True
except ImportError:
    MEDMNIST_AVAILABLE = False
    print("警告: medmnist 包未安装，MedMNIST 功能不可用。运行: pip install medmnist")

# 设置设备
device = torch.device('cpu' if 'cpu' in memtorch.__version__ else 'cuda')
print(f"使用设备: {device}")

# ==========================================
# 数据集模式配置 - 修改此处切换数据集
# ==========================================
# 可选值: 'fashion_mnist' 或 'med_mnist'
DATASET_MODE = 'fashion_mnist'  # <-- 修改这里切换模式

# MedMNIST 子数据集配置（仅在 DATASET_MODE='med_mnist' 时生效）
# 可选: 'pathmnist', 'chestmnist', 'dermamnist', 'octmnist', 
#       'pneumoniamnist', 'retinamnist', 'breastmnist', 'bloodmnist',
#       'tissuemnist', 'organamnist', 'organcmnist', 'organsmnist'
MEDMNIST_DATASET = 'bloodmnist'

# 根据数据集获取类别信息
def get_dataset_config():
    """获取当前数据集配置"""
    if DATASET_MODE == 'fashion_mnist':
        return {
            'name': 'Fashion-MNIST',
            'num_classes': 10,
            'num_channels': 1,
            'class_names': ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
                           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'],
            'image_size': 28
        }
    elif DATASET_MODE == 'med_mnist':
        if not MEDMNIST_AVAILABLE:
            raise ImportError("medmnist 包未安装，无法使用 MedMNIST 数据集")
        
        info = INFO[MEDMNIST_DATASET]
        dataset_display_name = MEDMNIST_DATASET.replace('mnist', '-MNIST').title()
        
        # MedMNIST 中 RGB 3 通道的数据集
        rgb_datasets = ['pathmnist', 'dermamnist', 'octmnist', 'retinamnist', 'bloodmnist', 'breastmnist']
        
        return {
            'name': dataset_display_name,
            'num_classes': len(info['label']),
            'num_channels': 3 if MEDMNIST_DATASET in rgb_datasets else 1,
            'class_names': [info['label'][str(i)] for i in range(len(info['label']))],
            'image_size': 28
        }
    else:
        raise ValueError(f"未知的数据集模式: {DATASET_MODE}")

# 打印当前配置
print(f"数据集模式: {DATASET_MODE}")
if DATASET_MODE == 'med_mnist':
    print(f"MedMNIST 子数据集: {MEDMNIST_DATASET}")

# 定义网络结构
class Net(nn.Module):
    def __init__(self, num_classes=10, num_channels=1):
        super(Net, self).__init__()
        self.num_classes = num_classes
        self.num_channels = num_channels
        
        self.conv1 = nn.Conv2d(num_channels, 20, 5, 1)
        self.conv2 = nn.Conv2d(20, 50, 5, 1)
        self.fc1 = nn.Linear(4*4*50, 500)
        self.fc2 = nn.Linear(500, num_classes)
        self._initialize_weights()

    def _initialize_weights(self):
        """Kaiming初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2, 2)
        x = x.view(-1, 4*4*50)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def load_dataset(batch_size=256):
    """统一数据加载接口，支持 Fashion-MNIST 和 MedMNIST
    归一化参数基于训练集计算，然后同时应用于训练集和测试集
    """
    config = get_dataset_config()
    num_channels = config['num_channels']
    
    print(f"正在加载 {config['name']} 数据集...")
    
    if DATASET_MODE == 'fashion_mnist':
        # 先加载原始数据（不归一化）以计算统计值
        raw_transform = transforms.ToTensor()
        
        raw_train = datasets.FashionMNIST(
            root='./data', 
            train=True, 
            download=True, 
            transform=raw_transform
        )
        
        # 计算训练集的均值和标准差
        loader = DataLoader(raw_train, batch_size=len(raw_train), shuffle=False)
        data = next(iter(loader))[0]
        mean = data.mean().item()
        std = data.std().item()
        print(f"训练集统计值: 均值={mean:.4f}, 标准差={std:.4f}")
        
        # 使用训练集统计值构建归一化变换
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((mean,), (std,))
        ])
        
        # 重新加载训练集（带归一化）
        train_dataset = datasets.FashionMNIST(
            root='./data', 
            train=True, 
            download=False,
            transform=transform
        )
        
        # 加载测试集，使用训练集的归一化参数
        test_dataset = datasets.FashionMNIST(
            root='./data', 
            train=False, 
            download=True, 
            transform=transform
        )
        
    elif DATASET_MODE == 'med_mnist':
        # 动态导入指定的 MedMNIST 数据集类
        dataset_class_name = MEDMNIST_DATASET[:-5].capitalize() + 'MNIST'  # 移除末尾的'mnist'，添加'MNIST'
        dataset_module = __import__('medmnist', fromlist=[dataset_class_name])
        DatasetClass = getattr(dataset_module, dataset_class_name)
        
        # 加载原始数据计算统计值
        raw_train = DatasetClass(split='train', download=True, root='./data/medmnist')
        
        # 计算训练集的均值和标准差
        if num_channels == 1:
            # 灰度图像
            all_data = np.array([raw_train[i][0] for i in range(len(raw_train))])
            mean = float(all_data.mean()) / 255.0
            std = float(all_data.std()) / 255.0
        else:
            # RGB图像，逐通道计算
            all_data = np.array([raw_train[i][0] for i in range(len(raw_train))])
            mean = [float(all_data[:, :, :, i].mean()) / 255.0 for i in range(num_channels)]
            std = [float(all_data[:, :, :, i].std()) / 255.0 for i in range(num_channels)]
        
        print(f"训练集统计值: 均值={mean}, 标准差={std}")
        
        # 定义归一化变换
        if num_channels == 1:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((mean,), (std,))
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ])
        
        # 创建包装类以应用变换
        class MedMNISTWrapper:
            def __init__(self, medmnist_dataset, transform=None):
                self.dataset = medmnist_dataset
                self.transform = transform
                self.labels = medmnist_dataset.labels
                
            def __len__(self):
                return len(self.dataset)
                
            def __getitem__(self, idx):
                img, label = self.dataset[idx]
                if self.transform:
                    img = self.transform(img)
                # 确保label是标量
                if isinstance(label, np.ndarray):
                    label = label.item() if label.size == 1 else label[0]
                return img, label
        
        # 加载数据集并应用变换
        train_data_raw = DatasetClass(split='train', download=False, root='./data/medmnist')
        test_data_raw = DatasetClass(split='test', download=False, root='./data/medmnist')
        
        train_dataset = MedMNISTWrapper(train_data_raw, transform=transform)
        test_dataset = MedMNISTWrapper(test_data_raw, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    # Step 4: 打印数据一致性（防止 train/test 混淆）
    print("\n[DEBUG] Dataset sanity check:")
    train_sample, train_label = train_dataset[0]
    test_sample, test_label = test_dataset[0]
    print(f"Train label: {train_label}, Test label: {test_label}")
    print(f"Train mean: {train_sample.mean().item():.4f}, Test mean: {test_sample.mean().item():.4f}")
    
    return train_loader, test_loader, config['num_classes'], config['class_names']


def test(model, test_loader, show_progress=True):
    """测试模型准确率，带进度条"""
    model.eval()
    correct = 0
    total = 0
    
    iterator = tqdm(test_loader, desc="测试进度") if show_progress else test_loader
    
    with torch.no_grad():
        for data, target in iterator:
            output = model(data.to(device))
            pred = output.data.max(1)[1]
            correct += pred.eq(target.to(device).data.view_as(pred)).cpu().sum()
            total += target.size(0)
    
    accuracy = 100. * float(correct) / float(total)
    return accuracy


def test_with_predictions(model, test_loader, show_progress=True):
    """测试模型并返回预测结果和真实标签，用于混淆矩阵"""
    model.eval()
    all_preds = []
    all_targets = []
    
    iterator = tqdm(test_loader, desc="测试进度") if show_progress else test_loader
    
    with torch.no_grad():
        for data, target in iterator:
            output = model(data.to(device))
            pred = output.data.max(1)[1]
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.numpy())
    
    return np.array(all_preds), np.array(all_targets)


def train_model(epochs=50, learning_rate=1e-3, batch_size=256):
    """训练 DNN 模型，返回训练历史"""
    print("="*60)
    print("第1步: 训练深度神经网络 (DNN)")
    print("="*60)
    
    # 加载数据集并获取配置信息
    train_loader, test_loader, num_classes, class_names = load_dataset(batch_size=batch_size)
    config = get_dataset_config()
    
    # 创建模型（根据数据集配置通道数和类别数）
    model = Net(num_classes=num_classes, num_channels=config['num_channels']).to(device)
    print(f"模型配置: 输入通道={config['num_channels']}, 输出类别={num_classes}")
    
    # Step 5: 检查是否加载了旧权重
    import os
    if os.path.exists('trained_model.pt'):
        print("[WARNING] trained_model.pt exists. Make sure you're NOT loading it unintentionally.")
    
    # Step 1: 验证未训练模型的准确率
    print("\n[DEBUG] Evaluating untrained model...")
    init_acc = test(model, test_loader)
    print(f"[DEBUG] Initial (untrained) test accuracy: {init_acc:.2f}%")
    
    # Step 3: 随机标签测试（检测是否存在信息泄漏）
    print("\n[DEBUG] Running random label test...")
    for data, target in train_loader:
        random_target = torch.randint(0, num_classes, target.shape)
        output = model(data.to(device))
        pred = output.data.max(1)[1]
        acc = pred.eq(random_target.to(device)).float().mean()
        print(f"[DEBUG] Random label accuracy: {acc.item()*100:.2f}%")
        break
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    # 使用 CosineAnnealingLR 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    print(f"使用 CosineAnnealingLR 调度器，T_max={epochs}")
    
    best_accuracy = 0
    
    # 记录训练历史
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'test_accuracy': [],
        'epochs': [],
        'learning_rates': []
    }
    
    for epoch in range(0, epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        num_batches = 0
        
        with tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]") as pbar:
            for batch_idx, (data, target) in enumerate(pbar):
                optimizer.zero_grad()
                output = model(data.to(device))
                loss = criterion(output, target.to(device))
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                pred = output.data.max(1)[1]
                train_correct += pred.eq(target.to(device).data.view_as(pred)).cpu().sum().item()
                train_total += target.size(0)
                num_batches += 1
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                
                # Step 2: 验证第一个batch后的准确率
                if epoch == 0 and batch_idx == 0:
                    print("\n[DEBUG] After FIRST batch update:")
                    acc_after_1batch = test(model, test_loader, show_progress=False)
                    print(f"[DEBUG] Accuracy after 1 batch: {acc_after_1batch:.2f}%")
                    break
        
        avg_loss = train_loss / num_batches
        train_accuracy = 100. * train_correct / train_total
        
        # 测试阶段
        test_accuracy = test(model, test_loader)
        print(f"Epoch [{epoch+1}/{epochs}] 平均损失: {avg_loss:.4f}, 训练准确率: {train_accuracy:.2f}%, 测试准确率: {test_accuracy:.2f}%")
        
        # 记录历史
        history['train_loss'].append(avg_loss)
        history['train_accuracy'].append(train_accuracy)
        history['test_accuracy'].append(test_accuracy)
        history['epochs'].append(epoch + 1)
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])
        
        # 保存最佳模型
        if test_accuracy > best_accuracy:
            torch.save(model.state_dict(), 'trained_model.pt')
            best_accuracy = test_accuracy
            print(f"  -> 保存最佳模型 (准确率: {best_accuracy:.2f}%)")
        
        # 更新学习率
        scheduler.step()
    
    print(f"\n训练完成! 最佳准确率: {best_accuracy:.2f}%")
    return model, train_loader, test_loader, history


def plot_training_curves(history, save_path='training_curves.png', csv_path='training_data.csv'):
    """绘制训练曲线（损失+训练准确率+测试准确率），并保存数据为CSV"""
    import pandas as pd
    
    # 保存数据为CSV
    df = pd.DataFrame({
        'Epoch': history['epochs'],
        'Train_Loss': history['train_loss'],
        'Train_Accuracy': history['train_accuracy'],
        'Test_Accuracy': history['test_accuracy'],
        'Learning_Rate': history['learning_rates']
    })
    df.to_csv(csv_path, index=False, float_format='%.6f')
    print(f"训练数据已保存至: {csv_path}")
    
    # 创建图形，使用双Y轴
    fig, ax1 = plt.subplots(figsize=(12, 7))
    
    # 左Y轴：损失
    color1 = '#e74c3c'  # 红色
    ax1.set_xlabel('Epoch', fontsize=14)
    ax1.set_ylabel('Training Loss', color=color1, fontsize=14)
    line1 = ax1.plot(history['epochs'], history['train_loss'], color=color1, 
                     linewidth=2.5, marker='o', markersize=6, label='Train Loss')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, alpha=0.3)
    
    # 右Y轴：准确率
    ax2 = ax1.twinx()
    color2 = '#3498db'  # 蓝色
    color3 = '#2ecc71'  # 绿色
    ax2.set_ylabel('Accuracy (%)', fontsize=14)
    
    line2 = ax2.plot(history['epochs'], history['train_accuracy'], color=color2, 
                     linewidth=2.5, marker='s', markersize=6, label='Train Accuracy')
    line3 = ax2.plot(history['epochs'], history['test_accuracy'], color=color3, 
                     linewidth=2.5, marker='^', markersize=6, label='Test Accuracy')
    ax2.tick_params(axis='y')
    ax2.set_ylim([0, 100])
    
    # 合并图例
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right', fontsize=12)
    
    plt.title('Training Curves: Loss & Accuracy', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"训练曲线已保存至: {save_path}")
    plt.close()


def plot_accuracy_comparison(dnn_accuracy, mdnn_accuracy, save_path='accuracy_comparison.png'):
    """绘制DNN vs MDNN准确率对比图"""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    models = ['DNN', 'MDNN']
    accuracies = [dnn_accuracy, mdnn_accuracy]
    colors = ['#3498db', '#e74c3c']
    
    bars = ax.bar(models, accuracies, color=colors, width=0.5, edgecolor='black', linewidth=1.5)
    
    # 在柱状图上添加数值
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%',
                ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    ax.set_ylabel('Accuracy (%)', fontsize=14)
    ax.set_title('DNN vs MDNN Accuracy Comparison', fontsize=16, fontweight='bold')
    ax.set_ylim([0, 100])
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"准确率对比图已保存至: {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path='confusion_matrix.png'):
    """绘制混淆矩阵"""
    # 获取类别名称
    if class_names is None:
        config = get_dataset_config()
        class_names = config['class_names']
    
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # 根据类别数量调整图形大小
    num_classes = len(class_names)
    figsize = max(10, num_classes * 0.8)
    fig, ax = plt.subplots(figsize=(figsize, figsize * 0.8))
    
    # 使用seaborn绘制热力图
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                square=True, cbar_kws={'label': 'Normalized Accuracy'})
    
    ax.set_xlabel('Predicted Label', fontsize=14)
    ax.set_ylabel('True Label', fontsize=14)
    config = get_dataset_config()
    ax.set_title(f'{config["name"]} Confusion Matrix (Normalized)', fontsize=16, fontweight='bold')
    
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"混淆矩阵已保存至: {save_path}")
    plt.close()


def convert_to_mdnn(model, test_loader):
    """将 DNN 转换为忆阻神经网络 (MDNN)，返回模型、准确率和预测结果"""
    print("\n" + "="*60)
    print("第2步: 将 DNN 转换为忆阻神经网络 (MDNN)")
    print("="*60)
    
    # 定义忆阻器模型
    reference_memristor = memtorch.bh.memristor.LinearIonDrift
    reference_memristor_params = {'time_series_resolution': 1e-10}
    
    print("正在转换模型...")
    patched_model = patch_model(
        copy.deepcopy(model),
        memristor_model=reference_memristor,
        memristor_model_params=reference_memristor_params,
        module_parameters_to_patch=[torch.nn.Conv2d,torch.nn.Linear],
        mapping_routine=naive_map,
        transistor=True,
        programming_routine=None,
        tile_shape=(128, 128),
        max_input_voltage=0.3,
        scaling_routine=naive_scale,
        ADC_resolution=16,
        ADC_overflow_rate=0.,
        quant_method='linear'
    )
    
    print("正在调优 MDNN...")
    patched_model.tune_()
    
    print("\n测试 MDNN 并获取预测结果 (可能需要较长时间)...")
    # 使用test_with_predictions同时获取预测结果和准确率
    mdnn_preds, mdnn_targets = test_with_predictions(patched_model, test_loader)
    mdnn_accuracy = 100. * float(np.sum(mdnn_preds == mdnn_targets)) / float(len(mdnn_targets))
    print(f"MDNN 测试准确率: {mdnn_accuracy:.2f}%")
    
    return patched_model, mdnn_accuracy, mdnn_preds, mdnn_targets


def set_seed(seed=42):
    """设置随机种子确保可复现性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) if torch.cuda.is_available() else None
    np.random.seed(seed)
    import random
    random.seed(seed)
    # 确保CuDNN的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"随机种子已设置为: {seed}")


def main():
    """主函数"""
    # 设置随机种子
    set_seed(42)
    
    # 获取数据集配置信息
    config = get_dataset_config()
    
    print("="*60)
    print(f"MemTorch {config['name']} 演示")
    print("="*60)
    print(f"数据集: {config['name']}")
    print(f"类别数: {config['num_classes']}, 输入通道: {config['num_channels']}")
    
    # 训练参数
    epochs = 50
    learning_rate = 1e-3  # Adam 适合较小的学习率
    batch_size = 256
    
    # 1. 训练 DNN
    model, train_loader, test_loader, history = train_model(
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size
    )
    
    # 绘制训练曲线
    plot_training_curves(history, save_path='training_curves.png')
    
    # 获取DNN最终准确率
    dnn_accuracy = history['test_accuracy'][-1]
    print(f"DNN最终测试准确率: {dnn_accuracy:.2f}%")
    
    # 获取DNN的预测结果（用于混淆矩阵）
    print("\n获取DNN预测结果用于混淆矩阵...")
    dnn_preds, dnn_targets = test_with_predictions(model, test_loader)
    
    # 2. 转换为 MDNN
    mdnn_model, mdnn_accuracy, mdnn_preds, mdnn_targets = convert_to_mdnn(model, test_loader)
    
    # 绘制DNN vs MDNN准确率对比
    plot_accuracy_comparison(dnn_accuracy, mdnn_accuracy, save_path='accuracy_comparison.png')
    
    # 直接使用MDNN测试时获取的预测结果绘制混淆矩阵
    print("\n使用MDNN测试结果绘制混淆矩阵...")
    plot_confusion_matrix(mdnn_targets, mdnn_preds, save_path='confusion_matrix.png')
    
    print("\n" + "="*60)
    print("所有步骤完成!")
    print("生成的图表文件:")
    print("  - training_curves.png (训练损失和准确率曲线)")
    print("  - accuracy_comparison.png (DNN vs MDNN准确率对比)")
    print("  - confusion_matrix.png (MDNN混淆矩阵)")
    print("="*60)


if __name__ == "__main__":
    main()
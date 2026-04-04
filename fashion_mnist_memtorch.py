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


# 设置设备
device = torch.device('cpu' if 'cpu' in memtorch.__version__ else 'cuda')
print(f"使用设备: {device}")


# 定义网络结构
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 20, 5, 1)
        self.conv2 = nn.Conv2d(20, 50, 5, 1)
        self.fc1 = nn.Linear(4*4*50, 500)
        self.fc2 = nn.Linear(500, 10)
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


def load_fashion_mnist(batch_size=256):
    """加载 Fashion-MNIST 数据集，带进度条显示下载进度
    归一化参数基于训练集计算，然后同时应用于训练集和测试集
    """
    print("正在加载 Fashion-MNIST 数据集...")
    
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
        download=False,  # 已下载
        transform=transform
    )
    
    # 加载测试集，使用训练集的归一化参数
    test_dataset = datasets.FashionMNIST(
        root='./data', 
        train=False, 
        download=True, 
        transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    return train_loader, test_loader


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


def train_model(epochs=20, learning_rate=1e-3, step_lr=5, batch_size=256):
    """训练 DNN 模型，返回训练历史"""
    print("="*60)
    print("第1步: 训练深度神经网络 (DNN)")
    print("="*60)
    
    train_loader, test_loader = load_fashion_mnist(batch_size=batch_size)
    model = Net().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)#新增weight decay
    best_accuracy = 0
    
    # 记录训练历史
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'test_accuracy': [],
        'epochs': []
    }
    
    for epoch in range(0, epochs):
        # 学习率衰减
        if epoch % step_lr == 0 and epoch > 0:
            learning_rate = learning_rate * 0.1
            for param_group in optimizer.param_groups:
                param_group['lr'] = learning_rate
            print(f"学习率调整为: {learning_rate}")
        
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
        
        # 保存最佳模型
        if test_accuracy > best_accuracy:
            torch.save(model.state_dict(), 'trained_model.pt')
            best_accuracy = test_accuracy
            print(f"  -> 保存最佳模型 (准确率: {best_accuracy:.2f}%)")
    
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
        'Test_Accuracy': history['test_accuracy']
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


def plot_confusion_matrix(y_true, y_pred, save_path='confusion_matrix.png'):
    """绘制混淆矩阵"""
    # Fashion-MNIST类别名称
    class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 使用seaborn绘制热力图
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                square=True, cbar_kws={'label': 'Normalized Accuracy'})
    
    ax.set_xlabel('Predicted Label', fontsize=14)
    ax.set_ylabel('True Label', fontsize=14)
    ax.set_title('Fashion-MNIST Confusion Matrix (Normalized)', fontsize=16, fontweight='bold')
    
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
        ADC_resolution=8,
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
    
    print("="*60)
    print("MemTorch Fashion-MNIST 演示")
    print("="*60)
    
    # 训练参数
    epochs = 20
    learning_rate = 1e-3  # Adam 适合较小的学习率
    step_lr = 5
    batch_size = 256
    
    # 1. 训练 DNN
    model, train_loader, test_loader, history = train_model(
        epochs=epochs,
        learning_rate=learning_rate,
        step_lr=step_lr,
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
    
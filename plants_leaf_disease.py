"""
MemTorch Fashion-MNIST 训练与转换脚本
基于 Tutorial.ipynb 简化版 - 移除非理想性分析，使用 Fashion-MNIST 数据集
"""
import os  # 新增：用于检测文件是否存在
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
from torchvision.datasets import ImageFolder
from torch.utils.data import random_split


# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")


# 定义网络结构
class Net(nn.Module):
    def __init__(self, num_classes=39):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 20, 5, 1)          # 改为 3 通道
        self.conv2 = nn.Conv2d(20, 50, 5, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))   # 新增：固定输出 4×4
        self.fc1 = nn.Linear(4*4*50, 500)             # 固定 800 维，不再依赖输入尺寸
        self.fc2 = nn.Linear(500, num_classes)        # 39 分类
        self._initialize_weights()

    def _initialize_weights(self):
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
        x = self.avgpool(x)          # 固定空间维度
        x = x.view(-1, 4*4*50)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def load_custom_dataset(data_path=None,
                        batch_size=128, img_size=128):
    if data_path is None:
        raise ValueError("必须指定 data_path")
    """加载自定义 ImageFolder 数据集，应用数据增强"""
    print(f"正在加载数据集: {data_path}")
    
    # ImageNet 标准值（RGB）
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    # 训练集：数据增强
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),      # 300×300 -> 128×128，降低计算量
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # 测试集：不做增强
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # 加载完整数据集（仅建立索引，不加载图像到内存）
    full_dataset = ImageFolder(root=data_path)
    total = len(full_dataset)
    train_size = int(0.8 * total)
    test_size = total - train_size
    print(f"总样本: {total}, 训练集: {train_size}, 测试集: {test_size}")
    
    # 固定种子划分
    train_subset, test_subset = random_split(
        full_dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # 包装类：给不同子集应用不同 transform
    class TransformSubset(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        def __getitem__(self, index):
            x, y = self.subset[index]
            if self.transform:
                x = self.transform(x)
            return x, y
        def __len__(self):
            return len(self.subset)
    
    train_dataset = TransformSubset(train_subset, train_transform)
    test_dataset = TransformSubset(test_subset, test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    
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


def train_model(data_path, epochs=50, learning_rate=1e-3, batch_size=32, img_size=224,
                model_save_path='trained_model.pt'):
    """训练 DNN 模型，使用 Cosine Annealing 学习率调度"""
    print("="*60)
    print("第1步: 训练深度神经网络 (DNN)")
    print("="*60)
    
    train_loader, test_loader = load_custom_dataset(data_path=data_path, batch_size=batch_size, img_size=img_size)
    model = Net().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    # ========== 新增：余弦退火调度器 ==========
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=epochs,           # 半个余弦周期 = 总 epoch 数
        eta_min=1e-6            # 最低学习率，避免掉到 0
    )
    # ==========================================
    
    best_accuracy = 0
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'test_accuracy': [],
        'epochs': []
    }
    
    for epoch in range(epochs):
        # ========== 删除原来的阶梯衰减代码 ==========
        # if epoch % step_lr == 0 and epoch > 0:
        #     learning_rate = learning_rate * 0.1
        #     ...
        # ============================================
        
        # 训练阶段（保持不变）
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
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'})
        
        avg_loss = train_loss / num_batches
        train_accuracy = 100. * train_correct / train_total
        
        # 测试阶段（保持不变）
        test_accuracy = test(model, test_loader)
        
        # ========== 新增：调度器步进 + 打印当前 lr ==========
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch [{epoch+1}/{epochs}] 平均损失: {avg_loss:.4f}, "
              f"训练准确率: {train_accuracy:.2f}%, 测试准确率: {test_accuracy:.2f}%, "
              f"当前学习率: {current_lr:.2e}")
        scheduler.step()
        # ==========================================
        
        history['train_loss'].append(avg_loss)
        history['train_accuracy'].append(train_accuracy)
        history['test_accuracy'].append(test_accuracy)
        history['epochs'].append(epoch + 1)
        
        if test_accuracy > best_accuracy:
            torch.save(model.state_dict(), model_save_path)  # 修改处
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
    class_names = [
    'Apple_scab', 'Apple_black_rot', 'Apple_cedar_apple_rust', 'Apple_healthy',
    'Background_without_leaves', 'Blueberry_healthy', 'Cherry_powdery_mildew',
    'Cherry_healthy', 'Corn_gray_leaf_spot', 'Corn_common_rust',
    'Corn_northern_leaf_blight', 'Corn_healthy', 'Grape_black_rot',
    'Grape_black_measles', 'Grape_leaf_blight', 'Grape_healthy',
    'Orange_haunglongbing', 'Peach_bacterial_spot', 'Peach_healthy',
    'Pepper_bacterial_spot', 'Pepper_healthy', 'Potato_early_blight',
    'Potato_healthy', 'Potato_late_blight', 'Raspberry_healthy',
    'Soybean_healthy', 'Squash_powdery_mildew', 'Strawberry_healthy',
    'Strawberry_leaf_scorch', 'Tomato_bacterial_spot', 'Tomato_early_blight',
    'Tomato_healthy', 'Tomato_late_blight', 'Tomato_leaf_mold',
    'Tomato_septoria_leaf_spot', 'Tomato_spider_mites_two-spotted_spider_mite',
    'Tomato_target_spot', 'Tomato_mosaic_virus', 'Tomato_yellow_leaf_curl_virus']
    
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # ========== 修改：大幅增大画布，适应39类密集标签 ==========
    fig, ax = plt.subplots(figsize=(18, 16))
    
    # 使用seaborn绘制热力图
    sns.heatmap(
        cm_normalized, 
        annot=True, 
        fmt='.2f', 
        cmap='Blues',
        xticklabels=class_names, 
        yticklabels=class_names,
        square=True,               # 改为False让格子自适应，避免强行正方形挤扁
        annot_kws={"size": 8},      # 格内数字字体缩小到6pt
        cbar_kws={'label': 'Normalized Accuracy', 'shrink': 0.8}  # 色条也缩小一点
    )
    
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)
    # ========== 修改：修正标题（原代码误写成了Rice） ==========
    ax.set_title('Plant Leaf Disease Confusion Matrix (Normalized)', fontsize=14, fontweight='bold', pad=20)
    
    # ========== 修改：标签字体缩小、旋转、对齐，避免重叠 ==========
    plt.xticks(rotation=60, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    
    plt.tight_layout()
    # ========== 修改：提高DPI到300，确保放大后仍清晰 ==========
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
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
        module_parameters_to_patch=[torch.nn.Linear],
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
    set_seed(42)
    
    # ========== 输出文件前缀（与之前一致） ==========
    OUTPUT_PREFIX = "plant_39class_"
    model_save_path = OUTPUT_PREFIX + 'trained_model.pt'
    
    data_path = r"D:\FAFU_work\memtorch_fashion_mnist\data\Plant_leave_diseases_dataset_with_augmentation"
    batch_size = 128
    img_size = 224
    epochs = 50
    
    # ========== 新增：检测已有权重文件，存在则跳过训练 ==========
    if os.path.exists(model_save_path):
        print(f"检测到已有权重文件: {model_save_path}，跳过训练，直接加载...")
        train_loader, test_loader = load_custom_dataset(data_path=data_path, batch_size=batch_size, img_size=img_size)
        model = Net(num_classes=39).to(device)  # 注意：显式指定39分类
        model.load_state_dict(torch.load(model_save_path, map_location=device))
        print("模型权重加载完成")
        history = None
    else:
        model, train_loader, test_loader, history = train_model(
            data_path=data_path,
            epochs=epochs,
            learning_rate=1e-3,
            batch_size=batch_size,
            img_size=img_size,
            model_save_path=model_save_path
        )
    
    # 绘制训练曲线（仅在训练后存在history时绘制，避免覆盖旧图）
    if history is not None:
        plot_training_curves(history, 
                             save_path=OUTPUT_PREFIX + 'training_curves.png',
                             csv_path=OUTPUT_PREFIX + 'training_data.csv')
    
    # 获取DNN最终准确率
    dnn_accuracy = test(model, test_loader)
    print(f"DNN最终测试准确率: {dnn_accuracy:.2f}%")
    
    # 获取DNN预测结果并绘制混淆矩阵
    print("\n获取DNN预测结果用于混淆矩阵...")
    dnn_preds, dnn_targets = test_with_predictions(model, test_loader)
    print("绘制DNN混淆矩阵...")
    plot_confusion_matrix(dnn_targets, dnn_preds, 
                          save_path=OUTPUT_PREFIX + 'confusion_matrix_dnn.png')
    
    # 2. 转换为 MDNN
    mdnn_model, mdnn_accuracy, mdnn_preds, mdnn_targets = convert_to_mdnn(model, test_loader)
    
    # 绘制DNN vs MDNN准确率对比
    plot_accuracy_comparison(dnn_accuracy, mdnn_accuracy, 
                             save_path=OUTPUT_PREFIX + 'accuracy_comparison.png')
    
    # 绘制MDNN混淆矩阵
    print("\n使用MDNN测试结果绘制混淆矩阵...")
    plot_confusion_matrix(mdnn_targets, mdnn_preds, 
                          save_path=OUTPUT_PREFIX + 'confusion_matrix_mdnn.png')
    
    print("\n" + "="*60)
    print("所有步骤完成!")
    print("生成的图表文件:")
    if history is not None:
        print(f"  - {OUTPUT_PREFIX}training_curves.png (训练损失和准确率曲线)")
        print(f"  - {OUTPUT_PREFIX}training_data.csv (训练数据CSV)")
    print(f"  - {OUTPUT_PREFIX}trained_model.pt (最佳模型权重)")
    print(f"  - {OUTPUT_PREFIX}accuracy_comparison.png (DNN vs MDNN准确率对比)")
    print(f"  - {OUTPUT_PREFIX}confusion_matrix_dnn.png (DNN混淆矩阵)")
    print(f"  - {OUTPUT_PREFIX}confusion_matrix_mdnn.png (MDNN混淆矩阵)")
    print("="*60)

if __name__ == "__main__":
    main()
    
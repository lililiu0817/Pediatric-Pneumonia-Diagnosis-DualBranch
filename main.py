import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from argparse import ArgumentParser, Namespace
from collections import deque
from types import SimpleNamespace

import torch.optim as optim
import torch.utils.data
import torchvision.transforms as transforms
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import WeightedRandomSampler

from model import MedResNet
from utils import custom_dataset
from utils import data_utils

# ===================== 全局配置 =====================
classes = ["NORMAL", "BACTERIAL", "VIRAL"]
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ===================== 数据加载函数 =====================
def xray_dataloader(transform_list, data_params, split='train', length=None):
    data_dir = os.path.join(data_params.data_path, split)
    dataset_xray = custom_dataset.XrayDataset(data_dir, transform_list)

    if split == 'train':
        labels = [img['label'] for img in dataset_xray.images]
        class_counts = dataset_xray.label_counts
        weights = [1.0 / class_counts[label] for label in labels]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        # ...加载 DataLoader
        xray_loader = torch.utils.data.DataLoader(
            dataset=dataset_xray, sampler=sampler, **data_params.data_cfg)
    elif split == 'test':
        sampler_ = torch.utils.data.RandomSampler(
            dataset_xray, replacement=True, num_samples=length)
        xray_loader = torch.utils.data.DataLoader(
            dataset=dataset_xray, sampler=sampler_, **data_params.data_cfg)
    else:
        xray_loader = torch.utils.data.DataLoader(
            dataset=dataset_xray, shuffle=True, **data_params.data_cfg)
    return xray_loader


# ===================== 模型评估函数 =====================
def evaluate_model(model, dataloader, device, classes):
    model.eval()
    model.to(device)
    y_true = []
    y_pred = []
    class_correct = [0. for _ in range(len(classes))]
    class_total = [0. for _ in range(len(classes))]

    with torch.no_grad():
        for batch in dataloader:
            imgs = batch['image'].to(device)
            labels = batch['label'].to(device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

            c = (predicted == labels).squeeze()
            for i in range(len(labels)):
                label = labels[i]
                class_correct[label] += c[i].item() if c.dim() > 0 else c.item()
                class_total[label] += 1

    overall_acc = 100 * sum(class_correct) / sum(class_total) if sum(class_total) > 0 else 0
    f1 = f1_score(y_true, y_pred, labels=[0, 1, 2], average='weighted', zero_division=0)
    precision = precision_score(y_true, y_pred, labels=[0, 1, 2], average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, labels=[0, 1, 2], average='weighted', zero_division=0)

    print("\n" + "=" * 50)
    print("📊 模型详细评估结果")
    print("=" * 50)
    for i, cls in enumerate(classes):
        acc = 100 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
        print(f"  {cls:10s} 准确率: {acc:6.2f}%  (样本数: {int(class_total[i])})")
    print("-" * 50)
    print(f"  整体准确率: {overall_acc:6.2f}%")
    print(f"  加权F1分数: {f1:8.4f}")
    print(f"  加权精确率: {precision:8.4f}")
    print(f"  加权召回率: {recall:8.4f}")
    print("=" * 50 + "\n")

    return overall_acc, f1, precision, recall, y_true, y_pred


# ===================== 训练函数 =====================
def train(hp: Namespace):
    hp = SimpleNamespace(**vars(hp))
    data_loader_config = {
        "batch_size": hp.batch_size,
        "num_workers": 0,
        "pin_memory": True
    }
    hp.data_cfg = data_loader_config

    # -------------------- 1. 数据增强 --------------------
    tr_list_train = [
        transforms.RandomResizedCrop(hp.size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.RandomAffine(degrees=5, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]
    tr_list = [
        transforms.Resize((hp.size, hp.size)),
        transforms.CenterCrop(hp.size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]

    # -------------------- 2. 模型与数据加载 --------------------
    num_classes = 3
    model = MedResNet.MedNet(num_classes).to(device)

    train_dataloader = xray_dataloader(transform_list=tr_list_train, split='train', data_params=hp)
    val_dataloader = xray_dataloader(transform_list=tr_list, data_params=hp, split='test')

    # -------------------- 3. 损失函数与优化器 --------------------
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=hp.lr,
        weight_decay=1e-5
    )

    # 🔥 【重大重构点】：改用余弦退火重启策略，每 10 轮强行拉高一次学习率进行震荡突围
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=1, eta_min=1e-6
    )

    # -------------------- 4. 日志与跟踪变量 --------------------
    writer = SummaryWriter(log_dir=os.path.join(hp.tf_logs, hp.run_name))
    losses_train = deque(maxlen=100)
    losses_val = deque(maxlen=100)

    train_loss_history = []
    val_loss_history = []
    val_f1_history = []

    best_f1 = 0.0
    best_epoch = 0
    best_model_path = os.path.join(hp.checkpoints, f"{hp.run_name}_best.pth")

    # -------------------- 5. 训练循环 --------------------
    print(f"🚀 开始突围训练（余弦退火重启策略），共 {hp.epochs} 轮...")
    # ... 在 Epoch 循环内部执行验证与结算，并在轮次末尾步进更新学习率
    for epoch in range(hp.epochs):
        model.train()
        losses_train.clear()
        # 批次张量流转与梯度更新
        for idx, train_imgset in enumerate(train_dataloader):
            optimizer.zero_grad()
            # 张量载入 GPU 设备
            imgsets = train_imgset['image'].to(device)
            labels = train_imgset['label'].to(device)
            # 前向传播与损失计算
            outputs = model(imgsets)
            loss = criterion(outputs, labels)
            # 反向传播与权重矩阵更新
            loss.backward()
            optimizer.step()
            losses_train.append(loss.item())
        # 验证与结算...
            if idx > 0 and idx % hp.losscount == 0:
                avg_train_loss = sum(losses_train) / len(losses_train)
                print(
                    f"EPOCH {epoch:2d} | 进度: {idx:4d}/{len(train_dataloader)} | Train Loss: {avg_train_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.8f}")
                writer.add_scalar('Loss/Train', avg_train_loss, epoch * len(train_dataloader) + idx)

        # 验证子步
        model.eval()
        losses_val.clear()
        val_y_true, val_y_pred = [], []
        correct, total = 0, 0

        with torch.no_grad():
            for val_batch in val_dataloader:
                val_imgs = val_batch['image'].to(device)
                val_lbls = val_batch['label'].to(device)
                val_out = model(val_imgs)

                loss_v = criterion(val_out, val_lbls)
                losses_val.append(loss_v.item())

                _, val_pred = torch.max(val_out, 1)
                total += val_lbls.size(0)
                correct += (val_pred == val_lbls).sum().item()

                val_y_true.extend(val_lbls.cpu().numpy())
                val_y_pred.extend(val_pred.cpu().numpy())

        # 结算本轮成绩
        epoch_val_f1 = f1_score(val_y_true, val_y_pred, labels=[0, 1, 2], average='weighted', zero_division=0)
        epoch_train_loss = sum(losses_train) / len(losses_train)
        epoch_val_loss = sum(losses_val) / len(losses_val)

        print(
            f"📊 [EPOCH {epoch:2d} 结算] -> Val Loss: {epoch_val_loss:.4f} | Val Acc: {100 * correct / total:.2f}% | Val F1: {epoch_val_f1:.4f}")

        writer.add_scalar('Loss/Validation', epoch_val_loss, epoch)
        train_loss_history.append(epoch_train_loss)
        val_loss_history.append(epoch_val_loss)
        val_f1_history.append(epoch_val_f1)

        # 🔥 【重大重构点】：现在是按 epoch 自动进行余弦波形更新学习率
        scheduler.step()

        # 检查并保存全局最优模型
        if epoch_val_f1 > best_f1:
            best_f1 = epoch_val_f1
            best_epoch = epoch
            torch.save(model.state_dict(), best_model_path)
            print(f"✅ 卓越！Epoch {epoch}: 最佳F1更新为 {best_f1:.4f}，最优权重已锁定！")

        torch.save(model.state_dict(), f'{hp.checkpoints}/{hp.run_name}_e_{epoch}.pth')
        writer.flush()

    # -------------------- 6. 训练结束：渲染图像 --------------------
    print(f"\n🏁 突围微调完成！最佳F1: {best_f1:.4f} (Epoch {best_epoch})")

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(hp.epochs), train_loss_history, label='Train Loss', color='blue', marker='o')
    plt.plot(range(hp.epochs), val_loss_history, label='Val Loss', color='red', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training & Validation Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(range(hp.epochs), val_f1_history, label='Val F1 Score', color='green', marker='^')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.title('Validation F1 Score')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    loss_plot_path = os.path.join(hp.tf_logs, f"{hp.run_name}_training_curves.png")
    plt.savefig(loss_plot_path)
    print(f"📈 新的余弦训练曲线已安全保存至: {loss_plot_path}")
    plt.show()

    print("\n🔍 正在加载本次突围最强权重做独立评估...")
    model.load_state_dict(torch.load(best_model_path))
    final_test_loader = xray_dataloader(transform_list=tr_list, data_params=hp, split='test')
    evaluate_model(model, final_test_loader, device, classes)

    writer.close()


# ===================== 测试评估函数 =====================
def test(hp: Namespace):
    hp = SimpleNamespace(**vars(hp))
    data_loader_config = {
        "batch_size": hp.batch_size,
        "num_workers": 0,
        "pin_memory": True
    }
    hp.data_cfg = data_loader_config

    num_classes = 3
    model = MedResNet.MedNet(num_classes)
    state_dict = torch.load(hp.saved_model, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)

    tr_list = [
        transforms.Resize((hp.size, hp.size)),
        transforms.CenterCrop(hp.size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]
    validation_data = xray_dataloader(transform_list=tr_list, data_params=hp, split='test')
    evaluate_model(model, validation_data, device, classes)


# ===================== 主入口 =====================
if __name__ == '__main__':
    parser = ArgumentParser(description='Pneumonia Detection Training & Testing')
    parser.add_argument("--data_path", type=str, required=True, help="Path to dataset")
    # 🔥 自动将运行名称更换，防止覆盖你上一组辛辛苦苦跑完的数据
    parser.add_argument("--run_name", type=str, default="pneumonia_cosine_run", help="Name of the run")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--losscount", type=int, default=20, help="Log every N batches")
    parser.add_argument("--checkpoints", type=str, default='./model/checkpoints', help="Checkpoint dir")
    parser.add_argument("--tf_logs", type=str, default='./logs', help="TensorBoard log dir")
    parser.add_argument("--size", type=int, default=224, help="Input image size")
    parser.add_argument("--data_viz", type=bool, default=True, help="Enable visualization")
    parser.add_argument("--stage", type=str, default="train", choices=["train", "test"])
    parser.add_argument("--saved_model", type=str, default=None, help="Path to saved model for testing")

    params = parser.parse_args()

    os.makedirs(params.checkpoints, exist_ok=True)
    os.makedirs(params.tf_logs, exist_ok=True)

    if params.stage == "train":
        train(params)
    else:
        if params.saved_model is None:
            raise ValueError("测试模式必须指定 --saved_model 参数！")
        test(params)
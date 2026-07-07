import os
import torch
from types import SimpleNamespace
import torch.optim as optim
from torch.utils.data import WeightedRandomSampler
from main import xray_dataloader, evaluate_model
from model import MedNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 三组训练配置
train_configs = [
    {
        "name": "策略1_无加权_固定lr",
        "use_weight": False,
        "use_sgdr": False,
        "lr": 1e-4,
        "epochs":30
    },
    {
        "name": "策略2_加权_固定lr",
        "use_weight": True,
        "use_sgdr": False,
        "lr": 1e-4,
        "epochs":30
    },
    {
        "name": "策略3_加权_余弦退火(最优)",
        "use_weight": True,
        "use_sgdr": True,
        "lr": 1e-4,
        "epochs":30
    }
]

def train_single(cfg, data_path):
    hp = SimpleNamespace(
        data_path=data_path, batch_size=16, size=224, epochs=cfg["epochs"],
        lr=cfg["lr"], checkpoints="./model/ablation_ckpt", tf_logs="./logs/ablation_tf",
        run_name=cfg["name"], losscount=20
    )
    os.makedirs(hp.checkpoints, exist_ok)
    os.makedirs(hp.tf_logs, exist_ok)
    # 数据增强、数据集复用main.py
    tr_list_train = [
        transforms.RandomResizedCrop(hp.size),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(0.1,0.1),
        transforms.RandomAffine(5, (0.05,0.05)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ]
    tr_test = [
        transforms.Resize((hp.size, hp.size)),
        transforms.CenterCrop(hp.size),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ]
    data_cfg = {"batch_size":hp.batch_size, "num_workers":0, "pin_memory":True}
    # 区分是否加权采样
    if cfg["use_weight"]:
        train_loader = xray_dataloader(tr_list_train, hp, split="train")
    else:
        train_ds = custom_dataset.XrayDataset(os.path.join(hp.data_path, "train"), tr_list_train)
        train_loader = torch.utils.data.DataLoader(train_ds, shuffle=True, **data_cfg)
    val_loader = xray_dataloader(tr_test, hp, split="test")
    model = MedNet(3).to(device)
    # 加载预训练权重同main.py
    state_dict = torch.load("./model/pretrain/resnet50-0676ba61.pth", map_location=device)
    model.load_state_dict(state_dict, strict=False)
    # 冻结前6层
    freeze_blocks = 6
    cnt = 0
    for child in model.children():
        if cnt < freeze_blocks:
            for p in child.parameters():
                p.requires_grad = False
        cnt +=1
    optimizer = optim.Adam(
        filter(lambda p:p.requires_grad, model.parameters()),
        lr=hp.lr, weight_decay=1e-5
    )
    # 学习率调度区分
    if cfg["use_sgdr"]:
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T0=10, eta_min=1e-6)
    else:
        scheduler = None
    criterion = torch.nn.CrossEntropyLoss().to(device)
    best_f1 = 0
    best_path = os.path.join(hp.checkpoints, f"{cfg['name']}_best.pth")
    for epoch in range(hp.epochs):
        model.train()
        train_loss = 0
        for batch in train_loader:
            imgs = batch["image"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        if scheduler:
            scheduler.step()
        # 验证集评估
        acc, f1, _, _, _, _ = evaluate_model(model, val_loader, device, ["NORMAL","BACTERIAL","VIRAL"])
        print(f"{cfg['name']} Epoch{epoch} Acc:{acc:.2f} F1:{f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), best_path)
    print(f"{cfg['name']}训练完成，最优F1={best_f1}，权重保存：{best_path}")
    return best_path

def eval_all_ckpt(ckpt_dir, data_path):
    """训练全部完成后批量评估三组权重，生成对比图表"""
    import pandas as pd
    import matplotlib.pyplot as plt
    res_list = []
    for cfg in train_configs:
        ckpt_path = os.path.join(ckpt_dir, f"{cfg['name']}_best.pth")
        model = MedNet(3).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        tr_test = [transforms.Resize((224, 224)),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize([0.485,0.456],[0.229,0.224,0.225])]
        hp = SimpleNamespace(data_path=data_path, batch_size=16, size=224)
        val_loader = xray_dataloader(tr_test, hp, split="test")
        acc, f1, prec, rec, _, _ = evaluate_model(model, val_loader, device, ["NORMAL","BACTERIAL","VIRAL"])
        res_list.append({
            "训练策略": cfg["name"],
            "准确率": round(acc,2),
            "加权F1": round(f1,4),
            "精确率": round(prec,4),
            "召回率": round(rec,4)
        })
    df = pd.DataFrame(res_list)
    df.to_csv("./logs/train_strategy_ablation.csv", index=False, encoding="utf-8-sig")
    # 绘图
    plt.rcParams["SimHei"]
    names = [r["训练策略"] for r in res_list]
    accs = [r["准确率"] for r in res_list]
    plt.bar(names, accs, color="#535FD7")
    plt.title("不同训练策略精度消融对比")
    plt.ylabel("准确率%")
    plt.xticks(rotation=10)
    plt.savefig("./logs/viz_gallery/train_strategy_ablation.png", dpi=150)
    plt.close()
    print("训练策略消融指标与图表已生成")

if __name__ == "__main__":
    DATA_ROOT = "./data/raw"
    # 依次训练三组模型
    for cfg in train_configs:
        train_single(cfg, DATA_ROOT)
    # 全部训练完成后批量评估绘图
    eval_all_ckpt("./model/ablation_ckpt", DATA_ROOT)
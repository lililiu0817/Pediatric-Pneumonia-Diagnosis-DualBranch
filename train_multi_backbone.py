import os
import torch
import torchvision.models as models
from types import SimpleNamespace
from main import xray_dataloader, evaluate_model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

backbone_list = [
    {"name":"ResNet50", "model_func": models.resnet50},
    {"name":"DenseNet121", "model_func": models.densenet121},
    {"name":"EfficientNetB0", "model_func": models.efficientnet_b0}
]

def build_backbone(name, model_func):
    net = model_func(weights="IMAGENET1K_V1")
    # 统一替换三分类头
    if "resnet" in name.lower():
        in_dim = net.fc.in_features
        net.fc = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(in_dim,3))
        # 冻结前6个Block
        freeze_cnt = 0
        for child in list(net.children())[:6]:
            for p in child.parameters():
                p.requires_grad = False
    elif "dense" in name.lower():
        in_dim = net.classifier.in_features
        net.classifier = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(in_dim,3))
        for child in list(net.features.children())[:6]:
            for p in child.parameters():
                p.requires_grad = False
    elif "efficient" in name.lower():
        in_dim = net.classifier[1].in_features
        net.classifier = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(in_dim,3))
        freeze_cnt = 0
        for child in list(net.features.children())[:8]:
            for p in child.parameters():
                p.requires_grad = False
    return net.to(device)

def train_single_backbone(cfg, data_path):
    hp = SimpleNamespace(
        data_path=data_path, batch_size=16, size=224, epochs=30, lr=1e-4,
        checkpoints="./model/backbone_ckpt", tf_logs="./logs/backbone_logs",
        run_name=cfg["name"], losscount=20
    )
    os.makedirs(hp.checkpoints, exist_ok=True)
    # 数据加载复用main
    tr_list_train = [
        transforms.RandomResizedCrop(hp.size),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(0.1,0.1),
        transforms.RandomAffine(5),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ]
    tr_test = [transforms.Resize((224)), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([0.485,0.456],[0.229,0.224,0.225])]
    data_cfg = {"batch_size":16, "num_workers":0, "pin_memory":True}
    train_loader = xray_dataloader(tr_list_train, hp, split="train")
    val_loader = xray_dataloader(tr_test, hp, split="test")
    model = build_backbone(cfg["name"], cfg["model_func"])
    optimizer = optim.Adam(filter(lambda p:p.requires_grad, model.parameters()), lr=hp.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T0=10, eta_min=1e-6)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    best_f1 = 0
    save_path = os.path.join(hp.checkpoints, f"{cfg['name']}_best.pth")
    for epoch in range(hp.epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            imgs = batch["image"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()
        acc, f1, _, _, _, _ = evaluate_model(model, val_loader, device, ["NORMAL","BACTERIAL","VIRAL"])
        print(f"{cfg['name']} Epoch{epoch} Acc:{acc:.2f} F1:{f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), save_path)
    print(f"{cfg['name']}训练完成，最优权重保存至{save_path}")
    return save_path

def eval_all_backbone(data_path):
    import pandas, matplotlib.pyplot
    res = []
    ckpt_root = "./model/backbone_ckpt"
    for cfg in backbone_list:
        ckpt = os.path.join(ckpt_root, f"{cfg['name']}_best.pth")
        net = cfg["model_func"]()
        net.load_state_dict(torch.load(ckpt, map_location=device))
        net.to(device).eval()
        tr_test = [transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([0.485,0.456],[0.229,0.224,0.225])]
        hp = SimpleNamespace(data_path=data_path, batch_size=16, size=224)
        val_loader = xray_dataloader(tr_test, hp, split="test")
        acc, f1, prec, rec, _, _ = evaluate(net, val_loader, device, ["NORMAL","BACTERIAL"])
        res.append({
            "骨干网络": cfg["name"],
            "准确率": round(acc,2),
            "加权F1": round(f1,4)
        })
    df = pd.DataFrame(res)
    df.to_csv("./logs/backbone_compare.csv", encoding="utf-8-sig")
    # 绘制对比柱状图
    plt.rcParams["font.family"] = ["SimHei"]
    names = [i["骨干网络"] for i in res]
    accs = [i["准确率"] for i in res]
    plt.bar(names, accs, color=["#2ecc71","#16408C","#C8439E"])
    plt.title("多骨干模型精度对比")
    plt.ylabel("准确率(%)")
    plt.savefig("./logs/viz_gallery/backbone_compare.png", dpi=150)
    plt.close()
    print("多骨干对比图表、指标表格生成完毕")

if __name__ == "__main__":
    DATA_ROOT = "./data/raw"
    # 依次训练三个骨干
    for bb in backbone_list:
        train_single_backbone(bb, DATA_ROOT)
    # 全部训练完成后评估绘图
    eval_all_backbone(DATA_ROOT)
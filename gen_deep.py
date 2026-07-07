from pipeline_engine import IntegratedDiagnosticPipeline
import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import torch

# 解决matplotlib中文方框乱码
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

DL_SAVE_DIR = "./logs/viz_gallery"
os.makedirs(DL_SAVE_DIR, exist_ok=True)

# 全局存储layer4输出特征
layer4_output = None
def hook_fn(module, inp, out):
    global layer4_output
    layer4_output = out

# 加载推理引擎（会执行SVM训练，无网络报错）
engine = IntegratedDiagnosticPipeline()
# 注册layer4前向钩子捕获特征
hook_handle = engine.model.layer4.register_forward_hook(hook_fn)

def generate_deep_fig(engine):
    global layer4_output
    base_dir = engine.base_dir
    transform = engine.transform
    device = engine.device

    # 统一正确列表变量名
    test_label_list = []
    dl_feat_list = []
    y_pred_dl = []
    split_path = os.path.join(base_dir, 'test')
    normal_path = os.path.join(split_path, "NORMAL")
    pn_path = os.path.join(split_path, "PNEUMONIA")

    engine.model.eval()
    with torch.no_grad():
        # 遍历正常样本 标签0
        for name in os.listdir(normal_path):
            # 过滤图片文件
            if not name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            gray = cv2.imread(os.path.join(normal_path, name), 0)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            tensor = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
            out = engine.model(tensor)
            # 提取2048维全局特征
            feat = torch.flatten(engine.model.avgpool(layer4_output), 1)
            dl_feat_list.append(feat.cpu().numpy()[0])
            pred = int(torch.argmax(out, dim=1).cpu())
            y_pred_dl.append(pred)
            # 修复之前变量名错误：统一 test_label_list
            test_label_list.append(0)

        # 遍历肺炎样本（细菌/病毒）
        for name in os.listdir(pn_path):
            if not name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            gray = cv2.imread(os.path.join(pn_path, name), 0)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            tensor = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
            out = engine.model(tensor)
            feat = torch.flatten(engine.model.avgpool(layer4_output), 1)
            dl_feat_list.append(feat.cpu().numpy()[0])
            pred = int(torch.argmax(out, dim=1).cpu())
            y_pred_dl.append(pred)
            if "bacteria" in name.lower():
                test_label_list.append(1)
            else:
                test_label_list.append(2)

    # 1. 绘制深度学习混淆矩阵
    cm_dl = confusion_matrix(test_label_list, y_pred_dl)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm_dl, annot=True, fmt='d', cmap="Blues",
                xticklabels=["正常", "细菌", "病毒"],
                yticklabels=["正常", "细菌", "病毒"])
    plt.title("ResNet50 混淆矩阵")
    plt.tight_layout()
    plt.savefig(f"{DL_SAVE_DIR}/4_deep_classification_matrix.png", dpi=150)
    plt.close()

    # 2. t-SNE 2维特征散点图
    tsne = TSNE(random_state=42)
    feat_2d = tsne.fit_transform(np.array(dl_feat_list))
    plt.figure(figsize=(8, 5))
    color_map = ["#3498db", "#e74c3c", "#2ecc71"]
    class_names = ["正常", "细菌性肺炎", "病毒性肺炎"]
    for cls_idx in [0, 1, 2]:
        mask = np.array(test_label_list) == cls_idx
        plt.scatter(feat_2d[mask, 0], feat_2d[mask, 1], c=color_map[cls_idx], s=20, label=class_names[cls_idx])
    plt.legend()
    plt.title("深度学习2048维特征t-SNE聚类")
    plt.tight_layout()
    plt.savefig(f"{DL_SAVE_DIR}/3_deep_feature_extraction_tsne.png", dpi=150)
    plt.close()

    print("✅ 两张深度学习全局图表已成功生成至 logs/viz_gallery")
    hook_handle.remove()

if __name__ == "__main__":
    generate_deep_fig(engine)
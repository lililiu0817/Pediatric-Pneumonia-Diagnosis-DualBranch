import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from pipeline_engine import IntegratedDiagnosticPipeline

# 全局路径（修正引号换行语法错误）
SAVE_PATH = "./logs/viz_gallery/preprocess_ablation.png"
CSV_OUT = "./logs/preprocess_ablation.csv"
TEST_DATA_ROOT = "./data/raw/test"
engine = IntegratedDiagnosticPipeline()
CLASS_LABEL_MAP = {"NORMAL":0, "BACTERIAL":1, "VIRAL":2}

# 4组预处理方案定义
prep_configs = [
    {"name": "无高斯+无CLAHE", "gauss":0, "clahe":0},
    {"name": "仅高斯滤波", "gauss":5, "clahe":0},
    {"name": "仅CLAHE增强", "gauss":0, "clahe":2.0},
    {"name": "完整预处理流水线", "gauss":5, "clahe":2.0}
]

def get_test_img_list():
    """读取测试集全部胸片+对应标签"""
    img_list = []
    label_list = []
    for cls_idx, cls_name in enumerate(["NORMAL", "BACTERIAL", "VIRAL"]):
        folder = os.path.join(TEST_DATA_ROOT, cls_name)
        if not os.path.exists(folder):
            continue
        for fname in os.listdir(folder):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                img_list.append(os.path.join(folder, fname))
                label_list.append(cls_idx)
    return img_list, label_list

def test_single_prep(gauss_k, clip_val, img_paths, true_labels):
    svm_preds = []
    dl_preds = []
    for path in img_paths:
        # 调用pipeline自定义预处理推理接口
        res = engine.run_custom_prep_infer(path, gauss_k, clip_val)
        svm_cls = CLASS_LABEL_MAP[res["svm_prediction"]]
        dl_cls = CLASS_LABEL_MAP[res["dl_prediction"]]
        svm_preds.append(svm_cls)
        dl_preds.append(dl_cls)
    acc_svm = round(accuracy_score(true_labels, svm_preds)*100, 2)
    acc_dl = round(accuracy_score(true_labels, dl_preds)*100, 2)
    return acc_svm, acc_dl

if __name__ == "__main__":
    test_imgs, test_labels = get_test_img_list()
    name_list = []
    svm_acc_list = []
    dl_acc_list = []
    # 遍历4组预处理方案批量测试
    for cfg in prep_configs:
        print(f"正在测试方案：{cfg['name']}")
        s_acc, d_acc = test_single_prep(cfg["gauss"], cfg["clahe"], test_imgs, test_labels)
        name_list.append(cfg["name"])
        svm_acc_list.append(s_acc)
        dl_acc_list.append(d_acc)
    # 绘制消融柱状图（修复savefig语法错误）
    plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    x = list(range(len(name_list)))
    w = 0.35
    plt.figure(figsize=(11,6))
    plt.bar([i-w/2 for i in x], svm_acc_list, width=w, color="#28A9A1", label="16维融合SVM")
    plt.bar([i+w/2 for i in x], dl_acc_list, width=w, color="#535FD7", label="ResNet50")
    plt.xticks(x, name_list, rotation=15)
    plt.ylabel("准确率(%)")
    plt.title("不同预处理方案消融对比实验")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(SAVE_PATH, dpi=150)
    plt.close()
    # 导出指标表格（修复dl_acc未定义，替换为dl_acc_list）
    df = pd.DataFrame({
        "预处理方案": name_list,
        "SVM准确率(%)": svm_acc_list,
        "ResNet准确率(%)": dl_acc_list
    })
    df.to_csv(CSV_OUT, encoding="utf-8-sig", index=False)
    print(f"预处理消融实验完成！图表：{SAVE_PATH}  指标表格：{CSV_OUT}")
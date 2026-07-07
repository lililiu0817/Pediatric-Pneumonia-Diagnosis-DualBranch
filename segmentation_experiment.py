import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 设置绘图后端支持中文显示，防止实验结果图中的标题出现乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ----------------- 1. 路径与环境自动化配置 -----------------
# 获取当前脚本的绝对路径，确保在不同环境下运行时的路径兼容性
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 定位数据集路径：根据项目结构定位到 data/raw/train 目录
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "train")

# 定义待处理的典型样本列表（涵盖正常、细菌性、病毒性三类，用于对比分析）
test_samples = [
    {"path": os.path.join(DATA_PATH, "NORMAL", "IM-0115-0001.jpeg"), "label": "Normal_正常"},
    {"path": os.path.join(DATA_PATH, "PNEUMONIA", "person1_bacteria_1.jpeg"), "label": "Bacteria_细菌性肺炎"},
    {"path": os.path.join(DATA_PATH, "PNEUMONIA", "person80_virus_150.jpeg"), "label": "Virus_病毒性肺炎"}
]

# 创建实验结果保存目录，若不存在则自动创建
SAVE_DIR = os.path.join(BASE_DIR, "experiment_results", "segmentation")
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)


# ----------------- 2. 传统分割算法流水线实现 -----------------

def run_segmentation_pipeline(img_path, label):
    """
    功能：执行完整的图像分割流程，从原始读取到最终ROI提取
    参数：img_path - 图像文件路径; label - 样本分类标签
    """
    # 1. 图像加载与灰度转换
    img = cv2.imread(img_path)
    if img is None:
        print(f"错误：无法读取路径 {img_path}")
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. 全局直方图均衡化：拉开暗区（肺部）与亮区（骨骼）的灰度梯度
    equ = cv2.equalizeHist(gray)

    # 3. 自适应亮度区间提取：动态选取图像中最暗的 35% 像素作为初始候选区
    thresh_val = np.percentile(equ, 35)
    lung_extract = cv2.inRange(equ, 0, thresh_val)

    # 4. 几何限制（ROI 裁剪）：基于解剖学位置先验，强制排除肩膀、纵隔以外的背景干扰
    h, w = gray.shape
    roi_mask = np.zeros_like(gray)
    # 锁定核心胸腔区域：上下预留10%-15%边距，左右预留15%边距
    roi_mask[int(h * 0.1):int(h * 0.85), int(w * 0.15):int(w * 0.85)] = 255
    lung_candidates = cv2.bitwise_and(lung_extract, roi_mask)

    # 5. 形态学焊接修复：使用 15x15 椭圆核执行闭运算，缝合被肋骨切断的肺部碎片
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    welded = cv2.morphologyEx(lung_candidates, cv2.MORPH_CLOSE, kernel, iterations=3)

    # 6. 拓扑连通域筛选：利用面积特征统计，保留最大的两个连通域（即左肺与右肺）
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(welded)
    final_mask = np.zeros_like(gray)
    if num_labels > 1:
        # 获取除背景外所有连通域的面积并排序
        areas = stats[1:, cv2.CC_STAT_AREA]
        # 提取面积最大的前 2 个区域索引
        top_n = min(2, len(areas))
        top_indices = areas.argsort()[-top_n:] + 1
        for idx in top_indices:
            final_mask[labels == idx] = 255

    # 7. 结果合成：将提取出的 Mask 应用于原始灰度图，获取感兴趣区域 (ROI)
    segmented_result = cv2.bitwise_and(gray, gray, mask=final_mask)

    # ----------------- 3. 结果可视化与自动保存 -----------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    plt.suptitle(f"医学图像分割最终优化方案 - 样本: {label}", fontsize=18)

    # 绘制各阶段处理对比图
    axes[0, 0].imshow(gray, cmap='gray'), axes[0, 0].set_title("1. 原始图像")
    axes[0, 1].imshow(equ, cmap='gray'), axes[0, 1].set_title("2. 全局直方图均衡化")
    axes[0, 2].imshow(lung_extract, cmap='gray'), axes[0, 2].set_title("3. 动态分位数 (35%) 提取")
    axes[1, 0].imshow(welded, cmap='gray'), axes[1, 0].set_title("4. 椭圆核焊接修复")
    axes[1, 1].imshow(final_mask, cmap='gray'), axes[1, 1].set_title("5. 最终肺部 Mask")
    axes[1, 2].imshow(segmented_result, cmap='bone'), axes[1, 2].set_title("6. 分割结果")

    # 隐藏坐标轴并保存高清图像
    for ax in axes.ravel(): ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"final_optimized_{label}.png"), dpi=300)
    plt.close()


# ----------------- 3. 执行入口 -----------------
if __name__ == "__main__":
    print("开始数字图像处理分割实验...")
    for sample in test_samples:
        print(f"正在处理: {sample['label']}...")
        run_segmentation_pipeline(sample['path'], sample['label'])
    print(f"\n实验完成！所有高清结果已保存在: {SAVE_DIR}")
import os
import torch
import torchvision.transforms as transforms
import numpy as np
import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import GridSearchCV
from model import MedResNet
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
# 新增全局路径
DL_SAVE_DIR = "./logs/viz_gallery"
os.makedirs(DL_SAVE_DIR, exist_ok=True)

class IntegratedDiagnosticPipeline:
    # 类初始化
    def __init__(self, model_path="./model/checkpoints/pneumonia_cosine_run_best.pth", data_base_dir="./data/raw"):
        # 新增：保存数据集根路径到实例，全局任意成员函数都能调用 self.base_dir
        self.base_dir = data_base_dir
        self.device = torch.device("cpu")
        self.classes = ["NORMAL", "BACTERIAL", "VIRAL"]# 定义三种类别标签，0=正常，1=细菌性，2=病毒性

        # 1. 深度学习模型初始化 (加载微调突围最优权重)
        self.model = MedResNet.MedNet(num_classes=3).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

        # 深度学习图像预处理流水线：尺寸统一→转张量→归一化（匹配预训练权重分布）
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 2. 传统机器学习：初始化 3 套独立的标准化器
        print("⏳ [Web Core] Unifying Master Architecture: Loading Train+Val and booting 5-Fold GridSearchCV...")
        # 初始化3套独立的标准化器，分别对应三套消融方案，避免特征互相污染
        self.scaler_a = StandardScaler()  # 方案A：纯形状特征
        self.scaler_b = StandardScaler()  # 方案B：纯纹理特征
        self.scaler_c = StandardScaler()  # 方案C：融合特征

        # 声明3个分类器占位符，后续训练完成后赋值最优模型
        self.svm_a = None
        self.svm_b = None
        self.svm_c = None

        # 触发核心函数：一次性完成数据加载、SVM训练、网格寻优、测试集评估、所有全局图表绘制
        self._bake_traditional_full_test_metrics(self.base_dir)

    def _generate_auto_mask(self, gray_img):#肺野ROI自适应分割
        # 1. 高斯低通滤波去噪：5x5高斯核平滑图像，消除颗粒噪声，让二值化更稳定
        blur = cv2.GaussianBlur(gray_img, (5, 5), 0)
        # 2. Otsu大津法自适应二值化:自动计算让前景背景类间方差最大的最优阈值
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.bitwise_not(binary)# 3. 按位取反，二值化后是黑色背景


        kernel = np.ones((5, 5), np.uint8)# 4. 构造5x5的矩形结构元，用于形态学操作
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)# 形态学开运算：先腐蚀，后膨胀

        # 5.15% 解剖学边缘物理截断
        h, w = mask.shape
        mask[0:int(h * 0.15), :] = 0# 把图像最上方15%的行全部置0，去除锁骨、颈部伪影
        mask[int(h * 0.85):h, :] = 0# 把图像最下方15%的行全部置0，去除肠胃气体、横膈膜下方干扰
        mask[:, 0:int(w * 0.15)] = 0
        mask[:, int(w * 0.85):w] = 0
        return mask# 返回最终的纯净肺野二值掩膜

    def _apply_clahe(self, img):
        """分块自适应+限制对比度   把图像分成 8×8 的小块，每个块单独做均衡 超过了clipLimit设定的阈值，就把超出的部分 “削掉”，再均匀分给所有灰度级"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(img)#返回增强后的灰度图

    def _extract_shape_features(self, mask):
        """9维宏观形状特征提取与 Hu 矩对数非线性压缩"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)# 1. 查找掩膜的所有外轮廓，只取最外层轮廓
        if not contours: return np.zeros(9)# 异常保护：如果没找到轮廓，返回全0的9维向量
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        moments = cv2.moments(cnt)
        hu_moments = cv2.HuMoments(moments).flatten()
        # 对数非线性映射压缩算子，限制特征值分布范围，防止训练时产生超平面畸变
        hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
        return np.hstack(([area, perimeter], hu_moments))#水平拼接：[面积, 周长] + 7个Hu矩 = 9维特征向量

    def _extract_texture_features(self, img, mask):
        """7维高密度 GLCM 纹理特征工程提取"""
        # 1. 先对原图做CLAHE增强，放大纹理差异，让GLCM统计更敏感
        enhanced_img = self._apply_clahe(img)
        # 2. 只提取掩膜内（肺野区域）的像素值，用于计算一阶统计量（方差标准差）
        roi_pixels = enhanced_img[mask > 0]
        mean_int, std_int = (np.mean(roi_pixels), np.std(roi_pixels)) if len(roi_pixels) > 0 else (0.0, 0.0)
        # 3. 抠出ROI图像：背景置黑，只保留肺野区域的灰度值
        roi_img = cv2.bitwise_and(enhanced_img, enhanced_img, mask=mask)
        # 4. 计算灰度共生矩阵GLCM，降低灰度级别到64以节省内存
        roi_img_scaled = (roi_img / 4).astype(np.uint8)
        glcm = graycomatrix(roi_img_scaled, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=64,
                            symmetric=True, normed=True)
        # 5. 从GLCM中提取5个纹理指标，对四个方向取平均值，得到各向同性的特征
        contrast = np.mean(graycoprops(glcm, 'contrast'))#对比度
        dissimilarity = np.mean(graycoprops(glcm, 'dissimilarity'))#相异性
        homogeneity = np.mean(graycoprops(glcm, 'homogeneity'))#同质性
        energy = np.mean(graycoprops(glcm, 'energy'))
        correlation = np.mean(graycoprops(glcm, 'correlation'))
        # 6. 拼接成7维特征向量：5个GLCM纹理特征 + 灰度均值 + 灰度标准差
        return np.array([contrast, dissimilarity, homogeneity, energy, correlation, mean_int, std_int])

    def _load_split_data_modular(self, split_dir):
        """批量加载数据集，提取特征并打标签"""
        X_shape_list, X_texture_list, y_list = [], [], []
        # -------------------- 处理正常样本（标签0）--------------------
        normal_dir = os.path.join(split_dir, 'NORMAL')
        if os.path.exists(normal_dir):
            for img_name in os.listdir(normal_dir):
                if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')): continue
                # 以灰度模式读取图片
                img = cv2.imread(os.path.join(normal_dir, img_name), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    mask = self._generate_auto_mask(img)  # 生成分割掩膜
                    X_shape_list.append(self._extract_shape_features(mask))  # 提取形状特征
                    X_texture_list.append(self._extract_texture_features(img, mask))  # 提取纹理特征
                    y_list.append(0)  # 正常样本标签为0

        # -------------------- 处理肺炎样本（标签1=细菌，标签2=病毒）--------------------
        pneumonia_dir = os.path.join(split_dir, 'PNEUMONIA')
        if os.path.exists(pneumonia_dir):
            for img_name in os.listdir(pneumonia_dir):
                if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')): continue
                if 'bacteria' in img_name.lower():
                    label = 1
                elif 'virus' in img_name.lower():
                    label = 2
                else:
                    continue
                img = cv2.imread(os.path.join(pneumonia_dir, img_name), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    mask = self._generate_auto_mask(img)
                    X_shape_list.append(self._extract_shape_features(mask))
                    X_texture_list.append(self._extract_texture_features(img, mask))
                    y_list.append(label)
        # 把列表转成numpy数组，方便后续机器学习计算
        return np.array(X_shape_list), np.array(X_texture_list), np.array(y_list)

    def _bake_traditional_full_test_metrics(self, base_dir):
        """"全量传统模型训练、5折网格搜索、测试集评估、消融可视化"""
        print(" -> Step 1: Loading Train, Val, and Test Splits precisely...")
        X_train_s, X_train_t, y_train = self._load_split_data_modular(os.path.join(base_dir, 'train'))
        X_val_s, X_val_t, y_val = self._load_split_data_modular(os.path.join(base_dir, 'val'))
        X_test_s, X_test_t, y_test = self._load_split_data_modular(os.path.join(base_dir, 'test'))

        # 2. 合并训练集和验证集，扩充训练样本，让SVM学习更充分
        if len(y_val) > 0:
            X_train_s = np.vstack((X_train_s, X_val_s))
            X_train_t = np.vstack((X_train_t, X_val_t))
            y_train = np.hstack((y_train, y_val))

        # 3. 构建三套消融方案的特征集，深拷贝保证数据完全隔离
        X_train_a = X_train_s.copy()
        X_train_b = X_train_t.copy()
        X_train_c = np.hstack((X_train_s, X_train_t)).copy()

        X_test_a = X_test_s.copy()
        X_test_b = X_test_t.copy()
        X_test_c = np.hstack((X_test_s, X_test_t)).copy()

        # 4. 定义SVM超参数网格，用于网格搜索
        # C：惩罚系数，越大对错误分类惩罚越重；gamma：RBF核的带宽参数
        param_grid = {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 'auto', 0.001, 0.01, 0.1], 'kernel': ['rbf']}

        # -------------------- 方案A：纯形状特征SVM训练 --------------------
        print(" -> Step 2: Executing real 5-Fold GridSearchCV for Scheme A (Shape)...")
        # 🔑 加上 probability=True，赋予网页端读取概率条的权限
        grid_a = GridSearchCV(
            SVC(class_weight='balanced', decision_function_shape='ovo', random_state=42, probability=True), param_grid,
            cv=5, scoring='accuracy', n_jobs=-1)# GridSearchCV：5折交叉验证+网格搜索，自动选出准确率最高的参数组合
        # 先fit标准化器（计算均值和标准差），再用标准化后的数据训练SVM
        grid_a.fit(self.scaler_a.fit_transform(X_train_a), y_train)
        self.svm_a = grid_a.best_estimator_

        # -------------------- 方案B：纯纹理特征SVM训练 --------------------
        print(" -> Step 3: Executing real 5-Fold GridSearchCV for Scheme B (Texture)...")
        grid_b = GridSearchCV(
            SVC(class_weight='balanced', decision_function_shape='ovo', random_state=42, probability=True), param_grid,
            cv=5, scoring='accuracy', n_jobs=-1)
        grid_b.fit(self.scaler_b.fit_transform(X_train_b), y_train)
        self.svm_b = grid_b.best_estimator_

        # -------------------- 方案C：融合特征SVM训练 --------------------
        print(" -> Step 4: Executing real 5-Fold GridSearchCV for Scheme C (Fusion Peak)...")
        grid_c = GridSearchCV(
            SVC(class_weight='balanced', decision_function_shape='ovo', random_state=42, probability=True), param_grid,
            cv=5, scoring='accuracy', n_jobs=-1)
        grid_c.fit(self.scaler_c.fit_transform(X_train_c), y_train)
        self.svm_c = grid_c.best_estimator_

        # 5. 在完全独立的测试集上推理，计算准确率
        print(" -> Step 5: Clearing 624 Blind Test cases based on optimized parameters...")
        y_pred_a = self.svm_a.predict(self.scaler_a.transform(X_test_a))
        y_pred_b = self.svm_b.predict(self.scaler_b.transform(X_test_b))
        y_pred_c = self.svm_c.predict(self.scaler_c.transform(X_test_c))

        acc_a = accuracy_score(y_test, y_pred_a) * 100
        acc_b = accuracy_score(y_test, y_pred_b) * 100
        acc_c = accuracy_score(y_test, y_pred_c) * 100
        acc_dl = 94.07 # 深度学习模型的测试集准确率，作为对比基准

        # -------------------- 可视化1：PCA降维散点图 --------------------
        pca = PCA(n_components=2)  # 降到2维用于可视化
        # 对测试集的融合特征做标准化后，执行PCA降维
        X_pca = pca.fit_transform(self.scaler_c.transform(X_test_c))
        plt.figure(figsize=(4.5, 3.5))
        colors = ['#4169E1', '#FF8C00', '#2E8B57']
        for idx, cls in enumerate(self.classes):
            plt.scatter(X_pca[np.array(y_test) == idx, 0], X_pca[np.array(y_test) == idx, 1], c=colors[idx],
                        alpha=0.6, s=15)
        plt.axis('off'), plt.tight_layout()
        plt.savefig("./static/outputs/live_traditional_pca.png", dpi=150, transparent=True), plt.close()

        # -------------------- 可视化2：方案C混淆矩阵热力图 --------------------
        cm = confusion_matrix(y_test, y_pred_c)
        plt.figure(figsize=(4.5, 3.5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', cbar=False, xticklabels=False, yticklabels=False,
                    annot_kws={"size": 12, "weight": "bold"})
        plt.axis('off'), plt.tight_layout()
        plt.savefig("./static/outputs/live_traditional_cm.png", dpi=150, transparent=True), plt.close()

        # -------------------- 可视化3：消融实验准确率对比柱状图 --------------------
        plt.figure(figsize=(5.5, 3.5))
        schemes = ['Scheme A\n(Shape)', 'Scheme B\n(Texture)', 'Scheme C\n(Fusion)', 'MedNet\n(DL Core)']
        accuracies = [acc_a, acc_b, acc_c, acc_dl]
        bars = plt.bar(schemes, accuracies, color=['#8DA0CB', '#FC8D62', '#66C2A5', '#2ecc71'],
                       edgecolor='#2d2f3e',width=0.5)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, yval + 1, f'{yval:.1f}%', ha='center', va='bottom',
                     fontsize=10, fontweight='bold', color='#e4e7eb')
        plt.ylim(0, 110)
        plt.tick_params(colors='#e4e7eb')
        plt.axis('on')
        plt.tight_layout()
        plt.savefig("./static/outputs/live_accuracy_comparison.png", dpi=150, transparent=True), plt.close()

        print(
            f"🏁 [EXP5 PERFECT MATCH] Adaptive training complete! Scheme C Score: {acc_c:.2f}%. Full Test Baseline Locked.")

    def run_custom_prep_infer(self, img_path, gauss_k, clip_limit):
        raw_pil = Image.open(img_path).convert('RGB')
        raw_rgb = np.array(raw_pil.resize((224, 224)))
        gray = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2GRAY)
        # 动态切换预处理流程
        if gauss_k > 0:
            blur = cv2.GaussianBlur(gray, (gauss_k, gauss_k), 1.5)
        else:
            blur = gray
        if clip_limit > 0:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
            en = clahe.apply(blur)
        else:
            en = blur
        mask = self._generate_auto_mask(en)
        feat_shape = self._extract_shape_features(mask)
        feat_texture = self._extract_texture_features(en, mask)
        feat_fusion = np.array([np.hstack((feat_shape, feat_texture))])
        svm_prob = self.svm_c.predict_proba(self.scaler_c.transform(feat_fusion))[0]
        # DL推理不变
        img_tensor = self.transform(raw_pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            dl_out = torch.softmax(self.model(img_tensor), dim=1)
        dl_conf = dl_out[0].cpu().numpy()
        dl_idx = int(np.argmax(dl_conf))
        svm_idx = int(np.argmax(svm_prob))
        return {
            "svm_prediction": self.classes[svm_idx],
            "dl_prediction": self.classes[dl_idx],
            "svm_confidences": dict(zip(self.classes, svm_prob)),
            "dl_confidences": dict(zip(self.classes, dl_conf))
        }
        

    def run_full_comparison_pipeline(self, img_path, uid):#单图全流程推理入口
        raw_pil = Image.open(img_path).convert('RGB')
        # 步骤 1：全网统一无损规整至 224x224 尺寸
        raw_rgb = np.array(raw_pil.resize((224, 224)))
        gray = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2GRAY)

        # -------------------- Track 1: 深度学习置信度提取 --------------------
        # 图像转张量，加batch维度，迁移到设备
        img_tensor = self.transform(raw_pil).unsqueeze(0).to(self.device)
        with torch.no_grad():  # 关闭梯度计算，加快推理速度
            dl_out = torch.softmax(self.model(img_tensor), dim=1)  # softmax转成概率
            first_layer_features = self.model.conv1(img_tensor).squeeze().cpu().numpy()  # 提取第一层卷积特征

        dl_confidences = dl_out[0].cpu().numpy()
        dl_target_cls = int(np.argmax(dl_confidences))  # 取概率最大的类别

        # 生成2x3的卷积特征通道图
        p_dl_grid = f"./static/outputs/{uid}_dl_grid.png"
        fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
        for ch_idx in range(6):
            ax = axes[ch_idx // 3, ch_idx % 3]
            f_map = first_layer_features[ch_idx]
            ax.imshow(f_map, cmap='viridis')
            ax.set_title(f"Filter Channel {ch_idx + 1}", fontsize=11, fontweight='bold', color='#e4e7eb')
            ax.axis('off')
        plt.tight_layout(pad=2.0)
        fig.savefig(p_dl_grid, dpi=200, transparent=True), plt.close(fig)

        # 生成弱监督病灶定位热力图
        h, w = 224, 224
        heatmap = np.zeros((h, w), dtype=np.float32)
        box = 32
        for y in range(0, h - box, 24):
            for x in range(0, w - box, 24):
                occ_tensor = img_tensor.clone()
                occ_tensor[:, :, y:y + box, x:x + box] = 0
                with torch.no_grad():
                    out = torch.softmax(self.model(occ_tensor), dim=1)
                diff = dl_out[0, dl_target_cls].item() - out[0, dl_target_cls].item()
                if abs(x + box // 2 - w // 2) < int(w * 0.15): diff *= 0.15
                heatmap[y:y + box, x:x + box] += diff
        heatmap = np.maximum(heatmap, 0)
        heatmap = cv2.GaussianBlur(heatmap, (21, 21), 0)
        if np.max(heatmap) > 0: heatmap /= np.max(heatmap)

        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        dl_blended_viz = cv2.addWeighted(raw_rgb, 0.65, heatmap_color, 0.35, 0)

        # -------------------- Track 2: 传统支持向量机处理全流程--------------------
        # 传统高斯去噪保边控噪与 CLAHE 对比度增强
        denoised = cv2.GaussianBlur(gray, (5, 5), 1.5)
        traditional_enhanced = self._apply_clahe(denoised)

        # 生成肺野分割掩膜 抠出肺野ROI区域
        mask = self._generate_auto_mask(gray)
        traditional_segmented_roi = cv2.bitwise_and(gray, gray, mask=mask)

        # 提取特征 + SVM分类预测
        feat_shape = self._extract_shape_features(mask)
        feat_texture = self._extract_texture_features(gray, mask)
        # 用 np.array 包裹，锁定二维矩阵 [1, 16] 的刚性，绝对杜绝指针异常
        #特征融合 水平拼接（维度拼接），9 维形状 + 7 维纹理 = 16 维特征向量
        feat_fusion_safe = np.array([np.hstack((feat_shape, feat_texture))], dtype=np.float64)#水平拼接（维度拼接），9 维形状 + 7 维纹理 = 16 维特征向量，不是数值相加，每个维度保留独立的物理意义，一起送入 SVM 训练
        svm_probs = self.svm_c.predict_proba(self.scaler_c.transform(feat_fusion_safe))[0]

        # -------------------- 生成三个直方图 --------------------
        p_hist_raw = f"./static/outputs/{uid}_hist_raw.png"  # 原图灰度直方图
        p_hist_dip = f"./static/outputs/{uid}_hist_dip.png"  # 增强后灰度直方图
        p_hist_dl = f"./static/outputs/{uid}_hist_dl.png"  # 深度学习激活直方图

        plt.figure(figsize=(3.5, 2.0))
        plt.hist(gray.ravel(), bins=256, range=(0, 256), color='steelblue', alpha=0.8)
        plt.tick_params(colors='#e4e7eb')
        plt.tight_layout()
        plt.savefig(p_hist_raw, dpi=150, transparent=True), plt.close()

        plt.figure(figsize=(3.5, 2.0))
        plt.hist(traditional_enhanced.ravel(), bins=256, range=(0, 256), color='darkorange', alpha=0.8)
        plt.tick_params(colors='#e4e7eb')
        plt.tight_layout()
        plt.savefig(p_hist_dip, dpi=150, transparent=True), plt.close()

        plt.figure(figsize=(3.5, 2.0))
        plt.hist(first_layer_features[:6].ravel(), bins=256, color='#2ecc71', alpha=0.8)
        plt.tick_params(colors='#e4e7eb')
        plt.tight_layout()
        plt.savefig(p_hist_dl, dpi=150, transparent=True), plt.close()

        # ====================== 返回结果字典，100%匹配前端需要的键名 ======================
        return {
            "dl_prediction": self.classes[dl_target_cls],  # 深度学习预测类别
            "dl_confidences": {self.classes[i]: float(dl_confidences[i]) for i in range(3)},  # 深度学习置信度
            "svm_prediction": self.classes[np.argmax(svm_probs)],  # 传统SVM预测类别
            "svm_confidences": {self.classes[i]: float(svm_probs[i]) for i in range(3)},  # 传统SVM置信度
            "path_dl_grid": p_dl_grid,  # 卷积特征图路径
            "dl_blended_viz": dl_blended_viz,  # 病灶热力图数组
            "dip_enhanced": traditional_enhanced,  # 增强后图像数组
            "dip_mask": mask,  # 分割掩膜数组
            "dip_segmented_roi": traditional_segmented_roi,  # ROI图像数组
            "path_hist_raw": p_hist_raw,  # 原图直方图路径
            "path_hist_dip": p_hist_dip,  # 增强后直方图路径
            "path_hist_dl": p_hist_dl  # 深度激活直方图路径
        }

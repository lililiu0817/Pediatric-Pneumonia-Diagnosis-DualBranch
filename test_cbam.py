import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline_engine import IntegratedDiagnosticPipeline
import glob

engine = IntegratedDiagnosticPipeline()

test_images = glob.glob("./data/raw/test/**/*.jpeg", recursive=True)[:3]
test_images += glob.glob("./data/raw/test/**/*.jpg", recursive=True)[:2]

print(f"测试图像数量: {len(test_images)}")

for i, img_path in enumerate(test_images):
    print(f"处理第 {i+1}/{len(test_images)} 张图片: {os.path.basename(img_path)}")
    try:
        result = engine.run_full_comparison_pipeline(img_path, f"test_cbam_{i}")
        print(f"  预测结果: DL={result['dl_prediction']}, SVM={result['svm_prediction']}")
        print(f"  CBAM空间注意力图: {result['path_cbam_sa']}")
        print(f"  CBAM通道注意力图: {result['path_cbam_ca']}")
    except Exception as e:
        print(f"  出错: {e}")

print("测试完成！CBAM注意力可视化图已生成到 static/outputs/ 目录")
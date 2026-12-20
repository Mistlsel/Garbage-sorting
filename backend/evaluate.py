import os
import numpy as np
import glob
import matplotlib
matplotlib.use('Agg')  # 无显示环境下保存图片
import matplotlib.pyplot as plt
from PIL import Image

from backend.predict import GarbagePredictor, CLASS_INFO

# 中文字体设置（避免图表中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def compute_metrics(y_true, y_pred, class_names):
    """
    手动计算分类指标，不依赖 sklearn
    返回: 报告文本, 混淆矩阵
    """
    n_classes = len(class_names)
    # 构建混淆矩阵：行=真实类别，列=预测类别
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[class_names.index(t), class_names.index(p)] += 1

    # 计算每个类别的 Precision / Recall / F1
    lines = []
    lines.append('=' * 70)
    lines.append('分类报告')
    lines.append('=' * 70)
    lines.append(f'{"类别":<15}{"Precision":>12}{"Recall":>10}{"F1-score":>11}{"Support":>10}')
    lines.append('-' * 70)

    total_correct = 0
    total_samples = 0

    for i, cls in enumerate(class_names):
        tp = cm[i, i]                              # 真正例
        fp = cm[:, i].sum() - tp                  # 假正例
        fn = cm[i, :].sum() - tp                  # 假反例
        support = cm[i, :].sum()                   # 该类别样本总数

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0  # 精确率
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0     # 召回率
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        lines.append(f'{cls:<15}{precision:>12.4f}{recall:>10.4f}{f1:>11.4f}{support:>10d}')

        total_correct += tp
        total_samples += support

    # 整体准确率
    accuracy = total_correct / total_samples if total_samples > 0 else 0.0
    lines.append('-' * 70)
    lines.append(f'{"accuracy":<15}{"":>12}{"":>10}{"":>11}{accuracy:>10.4f}')
    lines.append(f'{"总计":<15}{"":>12}{"":>10}{"":>11}{total_samples:>10d}')
    lines.append('=' * 70)

    return '\n'.join(lines), cm


def main():
    # 加载模型（自动识别架构）
    p = GarbagePredictor(model_path='models/best_model_resnet18.pth')
    class_names = p.classes  # 使用训练时的权威顺序

    y_true, y_pred = [], []

    # 遍历测试集所有图片
    print('正在评估测试集...')
    for cls_dir in sorted(glob.glob('splits/test/*')):
        cls_name = os.path.basename(cls_dir)  # 跨平台提取文件夹名
        imgs = (glob.glob(os.path.join(cls_dir, '*.jpg'))
                + glob.glob(os.path.join(cls_dir, '*.png'))
                + glob.glob(os.path.join(cls_dir, '*.jpeg'))
                + glob.glob(os.path.join(cls_dir, '*.bmp')))

        for img_path in imgs:
            try:
                img = Image.open(img_path).convert('RGB')
                r = p.predict(img)
                y_true.append(cls_name)
                y_pred.append(r['class_key'])
            except Exception as e:
                print(f'⚠️ 读取失败 {img_path}: {e}')

    print(f'共评估 {len(y_true)} 张图片\n')

    # 计算指标
    report, cm = compute_metrics(y_true, y_pred, class_names)
    print(report)

    # 保存报告到文件
    os.makedirs('models', exist_ok=True)
    with open('models/eval_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    # ---------- 绘制混淆矩阵 ----------
    display_names = [CLASS_INFO[c]['name'] for c in class_names]  # 用中文名显示

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap='Blues', interpolation='nearest')
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(len(class_names)),
           yticks=np.arange(len(class_names)),
           xticklabels=display_names,
           yticklabels=display_names,
           ylabel='真实类别',
           xlabel='预测类别',
           title='测试集混淆矩阵')

    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    # 在格子中标注数字
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')

    plt.tight_layout()
    plt.savefig('models/confusion_matrix.png', dpi=150)
    print('\n✅ 混淆矩阵已保存: models/confusion_matrix.png')
    print('✅ 分类报告已保存: models/eval_report.txt')


if __name__ == '__main__':
    main()
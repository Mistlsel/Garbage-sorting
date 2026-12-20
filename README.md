# Garbage-sorting
# 智能垃圾分类识别系统

基于 PyTorch + ResNet18 的六类垃圾图像分类系统，支持命令行推理与 Streamlit 可视化交互界面。

## 功能特性

- ️ **六类垃圾识别**：电池、纸板、厨余、纸张、塑料、植被
-  **迁移学习**：基于 ImageNet 预训练 ResNet18，小样本也能达到较高准确率
-  **双模型支持**：ResNet18（高精度）与轻量级 CNN（快速推理）可切换训练
-  **完整评估**：自动生成分类报告（Precision / Recall / F1）与混淆矩阵可视化
- ️ **Web 界面**：Streamlit 前端，支持图片上传、拖拽与实时预测
-  **自检机制**：内置 selfcheck 脚本，一键验证模型与类别映射是否正确

## 目录结构

```text
garbage-classifier/
├── backend/                        # 后端核心模块
│   ├── __init__.py
│   ├── models.py                   # 模型定义（ResNet18 / 轻量级 CNN）
│   ├── predict.py                  # 推理封装类 GarbagePredictor
│   ├── train.py                    # 训练脚本（含早停、最优权重保存）
│   ├── split_data.py               # 数据集划分脚本（train/val/test）
│   ├── evaluate.py                 # 测试集评估与混淆矩阵绘制
│   └── selfcheck.py                # 自检脚本（验证权重与类别映射）
│
├── frontend/
│   └── app.py                      # Streamlit 可视化界面
│
├── models/                         # 模型权重与训练产物
│   ├── best_model_resnet18.pth     # ResNet18 最优权重（已上传）
│   ├── best_model_baseline.pth     # 轻量级 CNN 权重（可选）
│   ├── class_names.json            # 类别索引映射（训练时生成）
│   ├── history_resnet18_*.json     # 训练曲线记录
│   ├── record_resnet18_*.json      # 单次训练元信息
│   ├── eval_report.txt             # 分类报告（评估后生成）
│   └── confusion_matrix.png        # 混淆矩阵图（评估后生成）
│
├── data/                           # 原始数据集（不上传，需自行准备）
│   ├── Battery/
│   ├── Cardboard/
│   ├── Food Organics/
│   ├── Paper/
│   ├── Plastic/
│   └── Vegetation/
│
├── splits/                         # 划分后的数据集（自动生成，不上传）
│   ├── train/
│   ├── val/
│   └── test/
│
├── requirements.txt                # 依赖清单
├── .gitignore
└── README.md

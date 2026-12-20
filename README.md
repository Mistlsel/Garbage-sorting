# ♻️ 智能垃圾分类助手（Garbage Sorting）

> 基于 ResNet18 迁移学习的六分类图像识别系统，附带 Streamlit 可视化交互界面，可完成数据划分、模型训练、测试评估与在线推理的完整流程。

## 一、项目简介

本项目实现了一个端到端的生活垃圾分类识别系统：

- **任务目标**：将上传的物品图像自动归入 6 个垃圾类别，并给出对应的垃圾属性（可回收物 / 厨余垃圾 / 有害垃圾 / 其他垃圾）与投放建议。
- **技术路线**：以 ImageNet 预训练的 **ResNet18** 为主模型进行迁移学习，并保留一个轻量级自定义 CNN 作为对比基线。
- **类别映射自洽**：训练阶段由 `ImageFolder` 自动生成类别顺序并落盘为 `class_names.json`，推理阶段共用同一份映射，从根本上避免「索引—类别名错位」导致的预测异常。
- **可复现**：训练脚本固定随机种子、关闭 cudnn 非确定性算法，结果可重复。

## 二、支持的类别

| 类别 key | 中文物品 | 垃圾属性 | 投放提示 |
| --- | --- | --- | --- |
| Battery | 废电池 | 有害垃圾 | 轻放，避免破损漏液，投入有害垃圾桶 |
| Cardboard | 废纸箱 | 可回收物 | 保持干燥、压平后投入可回收物垃圾桶 |
| Food Organics | 厨余垃圾 | 厨余垃圾 | 沥干水分后投入厨余垃圾桶 |
| Vegetation | 果皮/植物 | 厨余垃圾 | 沥干水分后投入厨余垃圾桶 |
| Plastic | 塑料制品 | 可回收物 | 倒空液体、压扁后投入可回收物垃圾桶 |
| Paper | 用过的纸巾 | 其他垃圾 | 遇水即溶且常带污渍，不可回收，投入其他垃圾桶 |

> 训练时 `ImageFolder` 按文件夹名字母序分配标签，因此类别索引固定为：`Battery=0, Cardboard=1, Food Organics=2, Paper=3, Plastic=4, Vegetation=5`。

## 三、目录结构

```text
Garbage sorting/
├── backend/                # 后端核心代码
│   ├── __init__.py
│   ├── split_data.py       # 数据集划分（train/val/test）
│   ├── dataset.py          # 数据加载与预处理（DataLoader）
│   ├── models.py           # 模型定义（ResNet18 / 轻量级 CNN）
│   ├── train.py            # 训练脚本
│   ├── predict.py          # 推理模块（类别映射自洽）
│   └── evaluate.py         # 测试集评估（分类报告 + 混淆矩阵）
├── frontend/
│   └── app.py              # Streamlit 可视化前端
├── data/                   # 原始图片（每类一个子文件夹）
├── splits/                 # 划分后的数据集（脚本自动生成）
├── models/                 # 权重、类别映射与评估产物
├── .gitignore
└── requirements.txt
```

## 四、环境配置

推荐使用 Python 3.10 及以上版本（本项目实测运行于 Python 3.13）。

```bash
# 创建虚拟环境（可选）
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

> 若使用 GPU 版 PyTorch，请按 https://pytorch.org 的官方指引安装匹配 CUDA 版本的 `torch` 与 `torchvision`，覆盖 `requirements.txt` 中的默认 CPU 版本即可。
>
> 首次运行 ResNet18 训练会联网下载 ImageNet 预训练权重（约 45 MB）。如网络受限，可手动下载 `resnet18-f37072fd.pth` 并放入 `%USERPROFILE%\.cache\torch\hub\checkpoints\` 目录。

## 五、数据准备

### 5.1 推荐数据来源

| 来源 | 说明 | 链接 |
| --- | --- | --- |
| **Trash-Optimizer Dataset（HF 镜像）** | 含电池等类别图像，适合有害垃圾样本补充 | https://hf-mirror.com/datasets/cpoisson/trash-optimizer-dataset/tree/main/battery |
| **RealWaste（UCI）** | 真实生活废弃物图像数据集，覆盖多类可回收 / 厨余 / 其他垃圾 | https://archive.ics.uci.edu/dataset/908/realwaste |

### 5.2 数据组织

将图片按类别放入 `data/` 目录，每个类别一个子文件夹，文件夹名需与类别 key 严格一致：

```text
data/
├── Battery/          # .jpg / .jpeg / .png / .bmp
├── Cardboard/
├── Food Organics/    # 文件夹名含空格是允许的，ImageFolder 可正常处理
├── Paper/
├── Plastic/
└── Vegetation/
```

每个类别建议不少于 100～200 张图像，类别间样本量尽量均衡。

## 六、使用方法

### 第一步：划分数据集

```bash
python -m backend.split_data
```

按 **70% / 15% / 15%** 的比例随机划分到 `splits/train`、`splits/val`、`splits/test`，结果可复现。

### 第二步：训练模型

```bash
# 训练 ResNet18 迁移学习模型（主模型）
python -m backend.train --model resnet18 --epochs 15

# 训练轻量级 CNN 对比基线（可选）
python -m backend.train --model baseline --epochs 15
```

训练完成后，`models/` 目录下会生成：

- `best_model_resnet18.pth`：验证集最优权重（权重内同时记录 `arch` 与 `class_names`，双重保险）
- `class_names.json` / `class_to_idx.json`：权威类别映射
- `history_*.json`：逐 epoch 训练曲线数据
- `record_*.json`：本次实验的配置与结果记录

常用参数：

```bash
python -m backend.train --model resnet18 --epochs 20 --batch_size 32 --lr 1e-3
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--model` | resnet18 | resnet18 / baseline |
| `--epochs` | 15 | 训练轮数 |
| `--batch_size` | 32 | 批大小 |
| `--lr` | 1e-3 | 学习率 |
| `--data_dir` | splits | 数据目录 |
| `--save_dir` | models | 权重保存目录 |
| `--seed` | 42 | 随机种子 |
| `--num_workers` | 2 | 数据加载进程数 |

### 第三步：测试集评估

```bash
python -m backend.evaluate
```

输出分类报告（各类别 Precision / Recall / F1）并保存：

- `models/eval_report.txt`
- `models/confusion_matrix.png`

> `evaluate.py` 的分类指标使用 NumPy 手写实现，**不依赖 scikit-learn**，可避免部分 Windows 环境下的 `vcomp140.dll` 缺失问题。

### 第四步：启动前端

```bash
streamlit run frontend/app.py
```

浏览器会自动打开交互页面：上传图片 → 点击「开始识别」→ 查看垃圾类别、投放提示与 Top-3 概率分布图。

> **缓存提示**：前端用 `@st.cache_resource` 常驻模型，重新训练后修改了权重，需 `Ctrl+C` 彻底停掉 streamlit 进程再重启，仅刷新浏览器不会重新加载。

## 七、推理接口

```python
from PIL import Image
from backend.predict import GarbagePredictor

predictor = GarbagePredictor(model_path='models/best_model_resnet18.pth')
result = predictor.predict(Image.open('sample.jpg').convert('RGB'))

print(result['info']['name'])       # 物品中文名
print(result['info']['type'])       # 垃圾属性
print(result['confidence'])         # 置信度 (0~1)
print(result['top3'])               # Top-3 (类别key, 概率) 列表
```

`GarbagePredictor` 会自动从权重文件读取 `arch` 字段匹配模型结构（ResNet18 或基线 CNN），并从 `class_names.json` 读取类别映射，无需手动指定顺序。

## 八、设计要点

1. **类别映射自洽**：训练端 `ImageFolder` 生成的字母序映射落盘为 `class_names.json`，推理端强制读取同一份文件，杜绝手写顺序错位。
2. **权重自描述**：checkpoint 中保存 `arch`、`class_names`、`val_acc`，便于加载时自动识别与核对。
3. **可复现实验**：固定 Python / NumPy / PyTorch 随机种子，`cudnn.deterministic=True`，对比实验公平。
4. **学习率调度**：采用 CosineAnnealing 余弦退火，配合早停保存最优权重，缓解过拟合。
5. **轻量级基线优化**：基线 CNN 使用「卷积 + BatchNorm + 全局平均池化」结构，参数量约 150 万，避免旧版全连接层参数过大导致训练缓慢。

## 九、常见问题

| 问题 | 解决办法 |
| --- | --- |
| `get_dataloaders() got an unexpected keyword argument 'data_dir'` | `dataset.py` 参数名未更新，使用与本仓库一致的版本 |
| `Error(s) in loading state_dict for ResNet: Missing key(s)` | 权重与模型结构不匹配；确认 `--model` 训练参数，`predict.py` 会自动读取 `arch` |
| `FileNotFoundError: models/best_model_resnet18.pth` | 尚未训练 ResNet18，或文件名与 `model_path` 不一致 |
| `FileNotFoundError: vcomp140.dll`（sklearn） | 重装 `scikit-learn`，或安装 VC++ Redistributable；本仓库 `evaluate.py` 已无需 sklearn |
| 推理结果集中输出同一类别 | 检查 `class_names.json` 是否为字母序；确认训练验证准确率是否已收敛 |

## 十、致谢与数据来源

- Trash-Optimizer Dataset — Hugging Face 镜像：https://hf-mirror.com/datasets/cpoisson/trash-optimizer-dataset
- RealWaste Dataset — UCI Machine Learning Repository：https://archive.ics.uci.edu/dataset/908/realwaste
- 主模型架构源自 torchvision 提供的 ImageNet 预训练 ResNet18。

## 十一、许可

本项目仅用于学习与研究用途。使用前请遵守各数据集的原始许可协议。

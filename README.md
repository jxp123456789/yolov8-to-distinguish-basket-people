# 🏀 YOLOv8 篮球目标检测项目

基于 YOLOv8n 的篮球目标检测模型，支持检测三类目标：**人(person)**、**篮球(basketball)**、**篮球框(basket)**

## 📋 环境要求

- Python >= 3.8
- PyTorch >= 1.8
- GPU 可选（推荐，训练和推理速度更快）

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name/code
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 运行检测

将测试图片命名为 `test.jpg` 放入 `code/` 目录，然后运行：

```bash
python use.py
```

### 4. 查看结果

- 标注结果图片：`result.jpg`
- 程序会自动弹出窗口显示识别结果

## 📁 项目结构

```
├── code/
│   ├── use.py           # 推理脚本（识别图片）
│   ├── tran.py          # 训练脚本（重新训练模型）
│   ├── data.yaml        # 数据集配置
│   └── basketball_train/
│       └── basketball_3class_model/
│           └── weights/
│               └── best.pt    # 训练好的模型权重
├── requirements.txt     # 依赖列表
├── .gitignore          # Git忽略配置
└── README.md           # 项目说明
```

## 🎯 支持的类别

| ID | 类别名 | 说明 |
|----|--------|------|
| 0 | person | 人物 |
| 1 | basketball | 篮球 |
| 2 | basket | 篮球框 |

## 🔧 参数说明

在 `use.py` 中可以调整以下参数：

- `conf=0.3`：置信度阈值，低于此值的检测结果将被过滤
- `iou=0.45`：IoU阈值，用于非极大值抑制(NMS)

## 📝 自定义测试图片

修改 `use.py` 中的 `TEST_IMG_PATH` 变量：

```python
TEST_IMG_PATH = "your_image.jpg"
```

## 📄 许可证

MIT License

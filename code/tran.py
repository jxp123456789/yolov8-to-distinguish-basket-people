from ultralytics import YOLO
import os

# ===================== 必须确认的配置 =====================
DATA_YAML_PATH = os.path.join(os.path.dirname(__file__), "data.yaml")
# ===================== 适配三类目标的参数 =====================
EPOCHS = 300  # 三类目标建议多训练几轮，提升识别精度
IMG_SIZE = 640  # 输入图片尺寸，保持不变
BATCH_SIZE = 4  # 显存小设2，显存大设8
DEVICE = 0  # 0=显卡，-1=CPU

# ===================== 开始训练 =====================
if __name__ == "__main__":
    # 加载YOLOv8n预训练模型（轻量化，训练快）
    model = YOLO("yolov8n.pt")

    # 执行训练（三类目标无需改代码，data.yaml会告诉模型类别数）
    results = model.train(
        data=DATA_YAML_PATH,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        patience=60,  # 三类目标多给10轮耐心，避免提前停止
        save=True,  # 保存最佳模型
        project="basketball_train",  # 结果保存文件夹
        name="basketball_3class_model",  # 改名区分三类模型
        exist_ok=True  # 覆盖已有文件夹
    )

    # 验证模型
    val_results = model.val()
    print(f"三类目标模型验证mAP值：{val_results.box.map:.4f}")
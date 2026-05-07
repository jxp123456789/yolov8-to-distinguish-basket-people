from ultralytics import YOLO
import cv2
import os

# ===================== 核心配置 =====================
# 模型路径（相对路径，方便其他用户使用）
MODEL_PATH = os.path.join(os.path.dirname(__file__), "basketball_train", "basketball_3class_model", "weights", "best.pt")
# 测试图片路径（用户需要放入测试图片）
TEST_IMG_PATH = "test.jpg"
# 结果保存路径（自动生成带标注的图片）
SAVE_IMG_PATH = "result.jpg"

# ===================== 推理+可视化 =====================
if __name__ == "__main__":
    # 加载模型
    model = YOLO(MODEL_PATH)
    print(f"✅ 模型加载成功：{MODEL_PATH}")

    # 执行推理（降低置信度阈值，避免漏检）
    # conf=0.3：显示置信度>30%的目标，能看到更多识别结果
    #iou=0.45,交并比为0.45用于去除相同的识别框（越大框越少）
    results = model(TEST_IMG_PATH, conf=0.3, iou=0.45)

    # 3. 生成带标注框的图片
    annotated_img = results[0].plot()  # 核心：生成可视化标注图

    # 保存结果图片
    cv2.imwrite(SAVE_IMG_PATH, annotated_img)
    print(f"📸 标注结果已保存至：{SAVE_IMG_PATH}")

    # # 5. 打印详细识别结果
    # print("\n🔍 详细识别结果：")
    # for box in results[0].boxes:
    #     # 获取类别名、置信度、坐标
    #     cls_id = int(box.cls)
    #     cls_name = results[0].names[cls_id]
    #     conf = float(box.conf)
    #     x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()  # 标注框坐标
    #
    #     print(f"  - 类别：{cls_name} | 置信度：{conf:.2f} | 坐标：({x1:.0f}, {y1:.0f})-({x2:.0f}, {y2:.0f})")

    # 显示标注图片
    cv2.imshow("Basketball Detection Result", annotated_img)
    cv2.waitKey(0)  # 按任意键关闭窗口
    cv2.destroyAllWindows()

    print("\n✅ 推理完成！")
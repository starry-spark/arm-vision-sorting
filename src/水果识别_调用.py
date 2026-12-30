# -*- coding: utf-8 -*-
"""
USB摄像头实时水果识别
模型: fruit_classifier/weights/best.pt (YOLOv8n-cls)
按键: Q=退出  S=截图
"""

import cv2
from ultralytics import YOLO
import os

# ===== 配置 =====
MODEL_PATH = r"D:\python learning\my_package\Computer_vision\fruit_classifier\weights\best.pt"
CAMERA_ID = 2
CONF_THRESHOLD = 0.4
SAVE_DIR = r"D:\python learning\my_package\Computer_vision\captures"

os.makedirs(SAVE_DIR, exist_ok=True)

# ===== 初始化模型 =====
print("Loading model...")
model = YOLO(MODEL_PATH)
class_names = list(model.names.values())
print(f"Model loaded, classes: {class_names}\n")

# ===== 初始化摄像头 =====
cap = None
for cid in [CAMERA_ID, 0, 1, 2]:
    cap = cv2.VideoCapture(cid, cv2.CAP_DSHOW)
    if cap.isOpened():
        print(f"Camera connected: ID={cid}")
        break
    cap.release()

if cap is None or not cap.isOpened():
    print("Error: No camera found")
    exit(1)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("=" * 50)
print("  Fruit Recognition - Live (English only)")
print("  Q=Quit  S=Save")
print("=" * 50)

def build_label(names, probs, threshold):
    """根据模型输出生成显示文本，返回 (文本, BGR 颜色)。

    置信度不足时不再只显示一个孤零零的 "?"，
    而是给出它最像的类别并加问号，方便现场判断。
    """
    if probs is None:
        return "No fruit detected", (0, 0, 255)

    top1_idx = probs.top1
    top1_conf = float(probs.top1conf)
    top5_idx = probs.top5
    top5_confs = [float(c) for c in probs.top5conf]

    eng1 = names[top1_idx]
    eng2 = names[top5_idx[1]] if len(top5_idx) > 1 else ""
    conf2 = top5_confs[1] if len(top5_confs) > 1 else 0.0

    if top1_conf >= threshold:
        label = f"{eng1}  {top1_conf:.0%}"
        if conf2 > 0.15:
            label += f"  |  {eng2}? {conf2:.0%}"
        return label, (0, 255, 0)

    # 低于阈值：仍显示倾向类别，用橙色 + 问号表示“不确定”
    return f"{eng1}?  {top1_conf:.0%}  (low conf)", (0, 165, 255)


# ===== 主循环 =====
frame_count = 0
label = "Loading..."
color = (255, 255, 255)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera read failed")
        break

    frame_count += 1

    # 每2帧推理一次
    if frame_count % 2 == 0:
        results = model(frame, verbose=False)
        label, color = build_label(model.names, results[0].probs, CONF_THRESHOLD)

    # 显示
    cv2.putText(frame, label, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, "Q:Quit | S:Save", (15, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

    cv2.imshow("Fruit Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == ord('Q'):
        break
    elif key == ord('s') or key == ord('S'):
        path = os.path.join(SAVE_DIR, f"fruit_{frame_count}.jpg")
        cv2.imwrite(path, frame)
        print(f"  Saved: {path}")

cap.release()
cv2.destroyAllWindows()
print("Done")

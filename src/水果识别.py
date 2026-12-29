# -*- coding: utf-8 -*-
"""
水果识别模型训练 —— YOLOv8n-cls（CPU优化，提升精度）
4类：Apple(苹果) / Banana(香蕉) / Grape(葡萄) / Strawberry(草莓)
"""

import shutil, random
from pathlib import Path
from ultralytics import YOLO

# ===== 配置 =====
DATASET_DIR = Path(r"D:\桌面\水果数据集（参考）")
WORK_DIR    = Path(r"D:\python learning\my_package\Computer_vision")

CLASS_MAP = {        # 文件夹名 → 英文标签
    "Apples":       "Apple",
    "Bananas":      "Banana",
    "Grapes":       "Grape",
    "strawberrys":  "Strawberry",
}
CN_MAP = {"Apple":"苹果","Banana":"香蕉","Grape":"葡萄","Strawberry":"草莓"}

IMGSZ   = 320       # 320×320，比224细节更多，CPU仍能接受
BATCH   = 16
EPOCHS  = 60        # 加多轮次
WORKERS = 4

# ===== Step 1: 准备数据集 (80/20) =====
print("Step 1: 准备数据集...")
ds = WORK_DIR / "fruit_dataset"
if ds.exists():
    shutil.rmtree(ds)

for split in ["train", "val"]:
    for cls in CLASS_MAP.values():
        (ds / split / cls).mkdir(parents=True, exist_ok=True)

total, per_class = 0, {}
for folder, cls_name in CLASS_MAP.items():
    imgs = list((DATASET_DIR / folder).glob("*.png")) \
         + list((DATASET_DIR / folder).glob("*.jpg")) \
         + list((DATASET_DIR / folder).glob("*.jpeg"))
    random.shuffle(imgs)
    n_train = int(len(imgs) * 0.8)
    for i, img in enumerate(imgs):
        dst = ds / ("train" if i < n_train else "val") / cls_name
        shutil.copy2(img, dst / img.name)
    per_class[cls_name] = len(imgs)
    total += len(imgs)
    print(f"  {CN_MAP[cls_name]}({cls_name}): {len(imgs)}张 → 训练{n_train} / 验证{len(imgs)-n_train}")

print(f"  总计: {total}张")

# ===== Step 2: 训练 =====
print(f"\nStep 2: 训练 (imgsz={IMGSZ}, epochs={EPOCHS}, batch={BATCH}, CPU)...")

model = YOLO("yolov8n-cls.pt")

model.train(
    data=str(ds),
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    workers=WORKERS,
    device="cpu",
    project=str(WORK_DIR),
    name="fruit_classifier",
    exist_ok=True,
    amp=False,
    cos_lr=True,
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    close_mosaic=0,         # 分类任务无需mosaic
    dropout=0.2,            # 加dropout防过拟合
    verbose=True,
)

# ===== Step 3: 验证 =====
print("\nStep 3: 验证...")
metrics = model.val(data=str(ds), split="val", device="cpu", verbose=False)
print(f"  Top-1: {metrics.top1:.2%}  |  Top-5: {metrics.top5:.2%}")

# 每类准确率
for cls_name in CLASS_MAP.values():
    cls_imgs = list((ds / "val" / cls_name).glob("*"))
    if cls_imgs:
        correct = 0
        for img in cls_imgs:
            r = model(str(img), verbose=False)
            if r[0].probs.top1 == list(CLASS_MAP.values()).index(cls_name):
                correct += 1
        print(f"  {CN_MAP[cls_name]}: {correct}/{len(cls_imgs)} ({correct/len(cls_imgs):.0%})")

print(f"\n模型: {WORK_DIR}\\fruit_classifier\\weights\\best.pt")
print("完成")

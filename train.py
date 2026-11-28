import os
import glob
import shutil
import random
from ultralytics import YOLO

# 1. Reset and create 70% Train / 15% Val / 15% Test folders
shutil.rmtree("yolo_dataset", ignore_errors=True)
for split in ["train", "val", "test"]:
    for sub in ["images", "labels"]:
        os.makedirs(f"yolo_dataset/{split}/{sub}", exist_ok=True)

# 2. Shuffle and split the 54 extracted frames
imgs = sorted(glob.glob("dataset_images/*.jpg"))
random.seed(42)
random.shuffle(imgs)

n = len(imgs)
t1, t2 = int(0.70 * n), int(0.85 * n)

for i, img_path in enumerate(imgs):
    split = "train" if i < t1 else ("val" if i < t2 else "test")
    shutil.copy(img_path, f"yolo_dataset/{split}/images/")
    
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    lbl_path = f"dataset_labels/{base_name}.txt"
    if os.path.exists(lbl_path):
        shutil.copy(lbl_path, f"yolo_dataset/{split}/labels/")

print(f"Dataset split complete: {t1} train, {t2 - t1} val, {n - t2} test images.")

# 3. Write data.yaml configuration
yaml_content = f"""path: {os.path.abspath("yolo_dataset")}
train: train/images
val: val/images
test: test/images

names:
  0: person
  1: belonging
"""
with open("data.yaml", "w") as f:
    f.write(yaml_content)

# 4. Fine-tune YOLOv11 on your custom dataset
model = YOLO("yolo11n.pt")
model.train(
    data="data.yaml",
    epochs=25,
    imgsz=640,
    project="runs",
    name="occupancy_model",
    exist_ok=True
)

# 5. Evaluate final accuracy on the unseen 15% holdout test set
best_model = YOLO("runs/occupancy_model/weights/best.pt")
best_model.val(
    data="data.yaml",
    split="test",
    project="runs",
    name="test_evaluation",
    exist_ok=True
)
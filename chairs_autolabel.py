import glob
import os
import cv2
from ultralytics import YOLO

DATASET_ROOT = "yolo_dataset_135"  # Matches yolo_dataset_135/{train,val,test}/{images,labels}

def box_overlap_with_existing(chair_xyxy, existing_xyxy_list):
    cx1, cy1, cx2, cy2 = chair_xyxy
    ccx, ccy = (cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0
    c_area = max((cx2 - cx1) * (cy2 - cy1), 1.0)

    for (tx1, ty1, tx2, ty2) in existing_xyxy_list:
        pw, ph = tx2 - tx1, ty2 - ty1
        exp_x1, exp_x2 = tx1 - pw * 0.12, tx2 + pw * 0.12
        exp_y1, exp_y2 = ty1 - ph * 0.05, ty2 + ph * 0.32
        if exp_x1 <= ccx <= exp_x2 and exp_y1 <= ccy <= exp_y2:
            return True
        ix1, iy1 = max(cx1, exp_x1), max(cy1, exp_y1)
        ix2, iy2 = min(cx2, exp_x2), min(cy2, exp_y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if (inter / c_area) > 0.20:
            return True
    return False

def generate_initial_chair_labels():
    teacher = YOLO("yolo11s.pt")
    splits = ["train", "val", "test"]
    added_total = 0

    for split in splits:
        img_dir = os.path.join(DATASET_ROOT, split, "images")
        lbl_dir = os.path.join(DATASET_ROOT, split, "labels")
        os.makedirs(lbl_dir, exist_ok=True)

        # Write classes.txt inside each labels/ folder for Roboflow auto-mapping
        with open(os.path.join(lbl_dir, "classes.txt"), "w") as cf:
            cf.write("person\nbelonging\nempty_chair\n")

        image_paths = sorted(
            glob.glob(os.path.join(img_dir, "*.jpg")) +
            glob.glob(os.path.join(img_dir, "*.jpeg")) +
            glob.glob(os.path.join(img_dir, "*.png"))
        )

        for img_path in image_paths:
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            stem = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(lbl_dir, f"{stem}.txt")

            kept_lines = []
            existing_boxes = []
            if os.path.exists(lbl_path):
                with open(lbl_path, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) != 5:
                            continue
                        cls_id = int(parts[0])
                        if cls_id in (0, 1):
                            kept_lines.append(line.strip())
                            xc, yc, bw, bh = map(float, parts[1:])
                            x1 = (xc - bw / 2.0) * w
                            y1 = (yc - bh / 2.0) * h
                            x2 = (xc + bw / 2.0) * w
                            y2 = (yc + bh / 2.0) * h
                            existing_boxes.append((x1, y1, x2, y2))

            res = teacher(img, conf=0.16, iou=0.45, imgsz=1280, classes=[56], verbose=False)[0]
            new_chairs = []
            for b in res.boxes:
                x1, y1, x2, y2 = map(float, b.xyxy[0])
                bw_px, bh_px = x2 - x1, y2 - y1
                aspect = bw_px / max(bh_px, 1.0)
                if bw_px < 16 or bh_px < 18 or aspect < 0.42 or aspect > 1.9:
                    continue
                if not box_overlap_with_existing((x1, y1, x2, y2), existing_boxes):
                    xc = ((x1 + x2) / 2.0) / w
                    yc = ((y1 + y2) / 2.0) / h
                    nw = bw_px / w
                    nh = bh_px / h
                    new_chairs.append(f"2 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

            with open(lbl_path, "w") as f:
                all_lines = kept_lines + new_chairs
                f.write("\n".join(all_lines) + ("\n" if all_lines else ""))
            added_total += len(new_chairs)

    with open(os.path.join(DATASET_ROOT, "classes.txt"), "w") as cf:
        cf.write("person\nbelonging\nempty_chair\n")

    print(f"[DONE] Added {added_total} auto-generated empty_chair (Class 2) boxes inside '{DATASET_ROOT}/'.")

if __name__ == "__main__":
    generate_initial_chair_labels()
# Experimental Ablation Study — Custom YOLO Occupancy Models

## Table 1: Overall Unseen Holdout Test Performance & Timing Across Iterations

| Run | Change Applied | Model | Frames | ImgSz | Epochs | Train Time | Test Time | Test Precision | Test Recall | Test mAP@50 | Speed (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run_01** | Baseline (6 frames/vid, yolo11n, 640px, 25 epochs) | `yolo11n.pt` | 54 | 640 | 25 | 9.6 min | 0.9 s | **55.6%** | **58.6%** | **57.2%** | 71.9 |
| **Run_02** | Resolution Upgrade: imgsz 640 -> 1280 (same 54 frames, yolo11n) | `yolo11n.pt` | 54 | 1280 | 25 | 38.1 min | 4.4 s | **72.6%** | **58.8%** | **66.8%** | 319.7 |
| **Run_03** | Cross-Gen Architecture: yolov8n (3.2M), 54 frames, imgsz=640 | `yolov8n.pt` | 54 | 640 | 25 | 8.52 min | 2.99 s | **72.9%** | **53.0%** | **60.9%** | 81.4 |
| **Run_04** | YOLOv8 Small: yolov8s (11.2M), 54 frames, imgsz=640 | `yolov8s.pt` | 54 | 640 | 25 | 19.79 min | 4.24 s | **58.1%** | **64.5%** | **61.4%** | 214.9 |
| **Run_05** | YOLOv11 Small: yolo11s (9.4M), 54 frames, imgsz=640 | `yolo11s.pt` | 54 | 640 | 25 | 20.92 min | 4.79 s | **57.4%** | **54.0%** | **54.5%** | 225.9 |
| **Run_06** | Dataset Expansion: yolo11n, 135 frames (15/vid), imgsz=640 | `yolo11n.pt` | 135 | 640 | 30 | 27.83 min | 5.08 s | **84.6%** | **66.2%** | **73.8%** | 87.6 |
| **Run_07** | Scale + Data + Aug: yolo11s, 135 frames, 640px, Mosaic+MixUp | `yolo11s.pt` | 135 | 640 | 35 | 80.52 min | 7.39 s | **75.8%** | **75.1%** | **77.5%** | 203.7 |
| **Run_08** | High-Res + Scale + Data: yolo11s, 135 frames, 960px, Mosaic+MixUp | `yolo11s.pt` | 135 | 960 | 35 | 179.67 min | 13.25 s | **79.9%** | **74.7%** | **80.4%** | 463.8 |

## Table 2: Per-Class Test Breakdown (`person` vs. `belonging`)

| Run | Change Applied | Person P | Person R | Person mAP@50 | Belonging P | Belonging R | Belonging mAP@50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run_01** | Baseline (6 frames/vid, yolo11n, 640px, 25 epochs) | 62.0% | 78.8% | 77.5% | 49.2% | 38.5% | 36.9% |
| **Run_02** | Resolution Upgrade: imgsz 640 -> 1280 (same 54 frames, yolo11n) | 86.4% | 74.6% | 85.0% | 58.8% | 43.1% | 48.6% |
| **Run_03** | Cross-Gen Architecture: yolov8n (3.2M), 54 frames, imgsz=640 | 79.8% | 75.3% | 85.2% | 65.9% | 30.8% | 36.6% |
| **Run_04** | YOLOv8 Small: yolov8s (11.2M), 54 frames, imgsz=640 | 66.5% | 85.9% | 82.4% | 49.8% | 43.1% | 40.5% |
| **Run_05** | YOLOv11 Small: yolo11s (9.4M), 54 frames, imgsz=640 | 78.8% | 74.1% | 84.2% | 36.1% | 33.8% | 24.8% |
| **Run_06** | Dataset Expansion: yolo11n, 135 frames (15/vid), imgsz=640 | 88.9% | 83.0% | 91.1% | 80.2% | 49.3% | 56.5% |
| **Run_07** | Scale + Data + Aug: yolo11s, 135 frames, 640px, Mosaic+MixUp | 79.3% | 92.0% | 92.0% | 72.2% | 58.1% | 63.1% |
| **Run_08** | High-Res + Scale + Data: yolo11s, 135 frames, 960px, Mosaic+MixUp | 82.6% | 90.0% | 93.5% | 77.2% | 59.3% | 67.2% |

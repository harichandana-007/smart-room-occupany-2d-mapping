# Smart Campus Library & Classroom Occupancy Detection with 2D Spatial Mapping

A privacy-preserving, 100% open-source indoor occupancy detection and 2D spatial visualization system built with **YOLOv11**, **OpenCV**, **Shapely**, and **Streamlit**.

## Key Features
- **Custom Two-Class Detection:** Fine-tuned YOLOv11 models detecting human occupants (`person`) and unattended desk items (`belonging`: backpacks, laptops, books, bottles).
- **Tri-State Seat Classification:** Classifies every seat into **FREE**, **OCCUPIED** (person present), or **HELD** (reserved by unattended belongings).
- **Hybrid Spatial Routing:**
  - **Option B (Pre-Calibrated Seat Polygons):** Uses saved `.json` seat templates (`classroom_seats.json`, `library_seats.json`, `atrium_seats.json`) to preserve exact room capacity under perspective occlusion.
  - **Option A (Zero-Setup Auto-2D Projection):** Projects detected bounding-box contact points directly onto a 2D top-down schematic for uncalibrated corridors or arbitrary photos.
- **Privacy-by-Design:** Processes frames locally in memory and discards raw imagery immediately after inference.

## 8-Run Ablation Study Highlights (Unseen Holdout Test Set)
| Run ID | Model & Configuration | Frames | ImgSz | Test Precision | Test Recall | Test mAP@50 | Speed (ms/frame) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run_01** | Baseline (`yolo11n`, 25 ep) | 54 | 640 | 55.6% | 58.6% | 57.2% | 71.9 ms |
| **Run_02** | Resolution Upgrade (`yolo11n`, 1280px) | 54 | 1280 | 72.6% | 58.8% | 66.8% | 319.7 ms |
| **Run_03** | Cross-Gen (`yolov8n`, 640px) | 54 | 640 | 72.9% | 53.0% | 60.9% | 81.4 ms |
| **Run_04** | YOLOv8 Small (`yolov8s`, 640px) | 54 | 640 | 58.1% | 64.5% | 61.4% | 214.9 ms |
| **Run_05** | YOLOv11 Small (`yolo11s`, 640px) | 54 | 640 | 57.4% | 54.0% | 54.5% | 225.9 ms |
| **Run_06** | Dataset Expansion (`yolo11n`, 15 frames/vid) | 135 | 640 | **84.6%** | 66.2% | 73.8% | **87.6 ms** |
| **Run_07** | Scale + Data + Aug (`yolo11s`, Mosaic+MixUp) | 135 | 640 | 75.8% | **75.1%** | 77.5% | 203.7 ms |
| **Run_08** | **Peak Accuracy (`yolo11s`, 960px, Mosaic+MixUp)** | **135** | **960** | **79.9%** | **74.7%** | **80.4%** | **463.8 ms** |

## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
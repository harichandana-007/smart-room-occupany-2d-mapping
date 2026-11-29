# Deep Learning-Based Library Occupancy Monitoring and 2D Floor Mapping

A privacy-preserving, 100% open-source indoor occupancy detection and 2D architectural floor mapping system built with **YOLOv11**, **OpenCV**, and **Streamlit**. 

Designed for university libraries, classrooms, and study spaces, the application processes live webcam feeds, videos, or photos locally on standard CPU hardware—stripping away raw personal imagery to render an anonymized, high-contrast 2D architectural schematic with real-time seat availability.

---

## Key Features

- **Zero-Calibration 2D Architectural Floor Mapping:** Automatically converts any camera perspective into a clean, black-and-white 2D architectural schematic (via bilateral filtering, adaptive Gaussian thresholding, and Canny edge fusion) without requiring manual per-room polygon setup.
- **Dual-Stream Detection Pipeline:**
  - **Custom Fine-Tuned YOLOv11 Detector:** Trained on multi-angle campus recordings to detect seated/standing occupants (`person`) and desk items (`belonging`) with geometric deduplication so a single person is never counted twice.
  - **Multi-Scale Pyramid Empty Chair Detector:** Scans the full frame (`1280px`) alongside a `3×2` grid of overlapping zoomed tiles (`960px`) to locate distant, back-row, and foreshortened empty chairs across arbitrary camera angles.
- **Intuitive Visual Occupancy Indicators:** Plots normalized spatial contact points onto the 2D floor schematic using **Blue** contact silhouette icons for occupied seats and **Green** silhouette icons for unoccupied seats, alongside live summary counters.
- **Privacy-by-Design Edge Processing:** Processes all frames locally in memory and discards raw RGB imagery immediately after inference, with an optional privacy blur toggle on the input preview.

---

## Model Highlights

- **Peak Accuracy Model (`Run_08` — `yolo11s`, 960px, Mosaic+MixUp):** **80.4% mAP@50** | **79.9% Precision** | **74.7% Recall**
- **Real-Time CPU Model (`Run_06` — `yolo11n`, 640px):** **73.8% mAP@50** | **84.6% Precision** | **87.6 ms/frame**

---

## Project Structure

```text
├── app.py                        # Main Streamlit dashboard & 2D architectural schematic engine
├── train.py                      # Single-run YOLOv11 training script
├── run_8_models.py               # Automated 8-run ablation benchmarking script
├── experiment_logger.py          # Metrics & epoch-by-epoch CSV/JSON logger
├── extract_frames.py             # Uniform video frame extractor & negative sampler
├── generate_all_report_graphs.py # 300-DPI publication chart generator
├── requirements.txt              # Python dependencies
└── runs/detect/runs/             # Saved champion model weights (Run_08 & Run_06 best.pt)
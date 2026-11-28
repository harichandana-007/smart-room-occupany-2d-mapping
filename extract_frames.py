import cv2
import os
import glob
import shutil

VIDEOS_DIR = "raw_videos"
OUTPUT_DIR = "dataset_images"
FRAMES_PER_VIDEO = 6  # Only 6 evenly spaced frames per video (avoids duplicate static frames)

# Clear old duplicate frames first
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

video_files = []
for ext in ("*.mp4", "*.mov", "*.avi", "*.mkv"):
    video_files.extend(glob.glob(os.path.join(VIDEOS_DIR, "**", ext), recursive=True))

total_saved = 0
for vid_path in video_files:
    cap = cv2.VideoCapture(vid_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_name = os.path.splitext(os.path.basename(vid_path))[0]

    # Pick evenly spaced frame indices (skipping the first 30 frames of camera adjustment)
    start_f = min(30, total_frames // 4)
    indices = [int(start_f + i * (total_frames - start_f - 1) / max(1, FRAMES_PER_VIDEO - 1)) for i in range(FRAMES_PER_VIDEO)]

    saved = 0
    for idx in sorted(set(indices)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            out_path = os.path.join(OUTPUT_DIR, f"{vid_name}_f{idx:05d}.jpg")
            cv2.imwrite(out_path, frame)
            total_saved += 1
            saved += 1
    cap.release()
    print(f"Saved {saved} distinct frames from {vid_name}")

print(f"\nDone! Replaced with {total_saved} clean, non-duplicate frames in '{OUTPUT_DIR}/'.")
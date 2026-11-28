import cv2

VIDEO_PATH = "raw_videos/VID_20261124_072155.mp4"  # Update to your exact classroom video filename

cap = cv2.VideoCapture(VIDEO_PATH)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * 0.95))
ret, frame = cap.read()
cap.release()

if ret:
    cv2.imwrite("classroom_demo.jpg", frame)
    print("Saved classroom_demo.jpg successfully!")
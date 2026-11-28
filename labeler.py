import cv2
import json
import numpy as np

VIDEO_PATH = "raw_videos/VID_20261124_083301.mp4"  # Update to your exact classroom filename

cap = cv2.VideoCapture(VIDEO_PATH)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
# Jump to the last 2 seconds (95% through the video)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * 0.95))
ret, orig_frame = cap.read()
cap.release()

if not ret:
    raise FileNotFoundError(f"Could not open {VIDEO_PATH}. Check the exact filename in raw_videos/.")

# Scale display window so it fits comfortably on your laptop screen
orig_h, orig_w = orig_frame.shape[:2]
scale = min(1100 / orig_w, 700 / orig_h, 1.0)
disp_frame = cv2.resize(orig_frame, (int(orig_w * scale), int(orig_h * scale)))

points = []
seats = {}
seat_idx = 1

def click_event(event, x, y, flags, params):
    global points, seat_idx, disp_frame
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        cv2.circle(disp_frame, (x, y), 4, (0, 0, 255), -1)
        if len(points) == 4:
            # Convert display coordinates back to original native video resolution
            native_pts = [[int(px / scale), int(py / scale)] for px, py in points]
            seat_name = f"Seat_{seat_idx:02d}"
            seats[seat_name] = native_pts

            pts_np = np.array(points, dtype=np.int32)
            cv2.polylines(disp_frame, [pts_np], True, (0, 255, 0), 2)
            cv2.putText(disp_frame, seat_name, points[0], cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            print(f"Saved {seat_name}")
            points.clear()
            seat_idx += 1
        cv2.imshow("Click 4 corners per classroom seat (Press 'q' to save)", disp_frame)

cv2.imshow("Click 4 corners per classroom seat (Press 'q' to save)", disp_frame)
cv2.setMouseCallback("Click 4 corners per classroom seat (Press 'q' to save)", click_event)

while True:
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()

with open("classroom_seats.json", "w") as f:
    json.dump(seats, f, indent=2)
print(f"Done! Saved {len(seats)} classroom seats to classroom_seats.json")
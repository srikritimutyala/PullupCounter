import cv2
import numpy as np
from ultralytics import YOLO

VIDEO_PATH = "videos/pullUpVideo.mp4"

# Load YOLOv8 pose model
model = YOLO("yolov8n-pose.pt")

cap = cv2.VideoCapture(VIDEO_PATH)

count = 0
state = "down"
BOX_SIZE = 20
BAR_THICKNESS = 4

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    if results and results[0].keypoints is not None:
        kpts = results[0].keypoints.xy

        if len(kpts) > 0:
            kp = kpts[0].cpu().numpy()

            # Keypoints
            nose = kp[0]
            left_wrist = kp[9]
            right_wrist = kp[10]

            # ----------------------
            # Draw head and hands
            # ----------------------
            for point, label, color in [
                (nose, "Head", (255, 0, 0)),
                (left_wrist, "Left Hand", (0, 255, 0)),
                (right_wrist, "Right Hand", (0, 255, 0))
            ]:
                x, y = int(point[0]), int(point[1])
                cv2.rectangle(frame, (x - BOX_SIZE, y - BOX_SIZE),
                              (x + BOX_SIZE, y + BOX_SIZE), color, 2)
                cv2.putText(frame, label, (x - BOX_SIZE, y - BOX_SIZE - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # ----------------------
            # Bar box
            # ----------------------
            bar_y = int((left_wrist[1] + right_wrist[1]) / 2)
            bar_top = bar_y - 5
            bar_bottom = bar_y + 5
            cv2.rectangle(frame, (0, bar_top),
                          (frame.shape[1], bar_bottom), (0, 255, 255), BAR_THICKNESS)
            cv2.putText(frame, "Bar", (10, bar_top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # ----------------------
            # Head-based dynamic threshold
            # ----------------------
            head_top = nose[1] - BOX_SIZE
            head_height = BOX_SIZE * 2
            # 75% of head above bar
            if state == "down" and (bar_y - head_top) / head_height >= 0.75:
                state = "up"
            elif state == "up" and nose[1] > bar_y:
                count += 1
                state = "down"

    # Display count
    cv2.putText(frame, f"Pull-ups: {count}", (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

    cv2.imshow("Pull-Up Counter (Head-based)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

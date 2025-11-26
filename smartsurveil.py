import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO models
weapon_model = YOLO("models/weapon_yolo.pt")
violence_model = YOLO("models/violence_yolo.pt")

# 0 -> webcam
cap = cv2.VideoCapture(0)

print("SmartSurveil Running... Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run weapon detection
    weapon_results = weapon_model(frame, stream=True)

    for r in weapon_results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0]

            if conf > 0.5:
                label = weapon_model.names[cls].upper()
                cv2.rectangle(frame, (int(x1), int(y1)),
                              (int(x2), int(y2)), (0, 0, 255), 2)
                cv2.putText(frame, f"WEAPON: {label} {conf:.2f}",
                            (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Run violence detection
    violence_results = violence_model(frame, stream=True)

    for r in violence_results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0]

            if conf > 0.5:
                label = violence_model.names[cls].upper()
                cv2.rectangle(frame, (int(x1), int(y1)),
                              (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(frame, f"VIOLENCE: {label} {conf:.2f}",
                            (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("SmartSurveil - Crime Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

from ultralytics import YOLO
import cv2

# Load model
model = YOLO("hemletYoloV8_100epochs (1).pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Class names (VERY IMPORTANT → match your dataset)
class_names = model.names
# Example: {0: 'head', 1: 'helmet', 2: 'person'} (check yours)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]

    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = class_names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # ✅ Color logic
        if label == "helmet":
            color = (0, 255, 0)  # GREEN
            text = "Helmet"
        else:
            color = (0, 0, 255)  # RED
            text = "No Helmet"

        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        # Put label
        cv2.putText(frame, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Helmet Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
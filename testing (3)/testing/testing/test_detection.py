import cv2
from ultralytics import YOLO
import time

model = YOLO('hemletYoloV8_100epochs (1).pt')
print("Model loaded. Classes:", model.names)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("ERROR: Cannot open camera!")
    exit(1)

print("Camera opened. Capturing and detecting...")
print("=" * 60)

# Capture one frame and save it for debugging
ret, test_frame = cap.read()
if ret:
    cv2.imwrite('test_frame.jpg', test_frame)
    print("Saved test frame as test_frame.jpg")
else:
    print("Failed to capture test frame")

for frame_num in range(1, 10):
    ret, frame = cap.read()
    if not ret:
        print(f"Frame {frame_num}: Failed to read")
        continue
    
    # Run detection
    results = model(frame, conf=0.01, verbose=False)[0]  # Very low confidence
    
    helmet_count = 0
    head_count = 0
    detections_text = []
    
    print(f"Frame {frame_num}: Found {len(results.boxes)} raw detections")
    
    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0]) if hasattr(box, 'conf') else 1.0
        
        print(f"  Detection: class={cls}, conf={conf:.3f}")
        
        if cls == 1:
            helmet_count += 1
            detections_text.append(f"helmet({conf:.2f})")
        elif cls == 0:
            head_count += 1
            detections_text.append(f"head({conf:.2f})")
        elif cls == 2:
            detections_text.append(f"person({conf:.2f})")
    
    # Log every detection
    det_str = " | ".join(detections_text) if detections_text else "NO DETECTIONS"
    status = "SAFE" if helmet_count > 0 else ("VIOLATION" if head_count > 0 else "EMPTY")
    
    print(f"Frame {frame_num:3d}: Helmets={helmet_count}, Heads={head_count} | Status={status:10s} | {det_str}")
    
    time.sleep(0.05)

cap.release()
print("=" * 60)
print("Test complete.")

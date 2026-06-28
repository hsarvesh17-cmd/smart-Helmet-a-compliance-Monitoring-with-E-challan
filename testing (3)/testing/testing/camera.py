import cv2
from ultralytics import YOLO
import threading
import time
import queue
import numpy as np
from collections import Counter, deque

class Camera:
    def __init__(self, model_path="hemletYoloV8_100epochs (1).pt"):
        self.frame_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue(maxsize=2)
        self.latest_frame = None  # Store latest frame for smooth streaming

        # Try multiple backends for camera initialization
        self.cap = None
        backends = [
            (cv2.CAP_DSHOW, "CAP_DSHOW"),
            (0, "Default (index only)"),
            (cv2.CAP_V4L2, "CAP_V4L2"),
            (cv2.CAP_MSMF, "CAP_MSMF"),
        ]
        
        for backend, name in backends:
            try:
                print(f"[Camera] Trying backend: {name}")
                cap_test = cv2.VideoCapture(0, backend)
                if cap_test.isOpened():
                    self.cap = cap_test
                    print(f"[Camera] ✓ Successfully opened with {name}")
                    break
                else:
                    cap_test.release()
                    print(f"[Camera] ✗ {name} failed")
            except Exception as e:
                print(f"[Camera] Exception with {name}: {e}")
        
        if self.cap and self.cap.isOpened():
            print("[Camera] Camera opened successfully.")
            try:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
            except Exception as e:
                print(f"[Camera] Warning: failed to set camera properties: {e}")
        else:
            print("[Camera] ERROR: Camera failed to open with all backends! Check if another app is using the webcam.")

        self.model = YOLO(model_path)
        self.class_names = self.model.names
        # Write model class names to a debug file for inspection
        try:
            with open('model_names_debug.txt', 'w', encoding='utf-8') as mf:
                mf.write(str(self.class_names))
        except Exception as e:
            print(f"[Camera] Could not write model_names_debug.txt: {e}")
        print(f"[Camera] Model loaded. Classes: {self.class_names}")

        self.running = True
        self.is_initialized = True

        self.fines = []
        self.last_fine_time = 0
        self.cooldown = 5
        
        # Statistics tracking
        self.helmet_detections = 0
        self.violations = 0
        self.last_violation_state = False
        self.frame_count = 0
        self.debug_frame_interval = 10  # Log every 10 frames for faster diagnostics

        self.current_status = "unknown"
        self.state_history = deque(maxlen=12)
        self.state_threshold = 8
        self.helmet_min_confidence = 0.05  # Lowered from 0.15
        self.head_min_confidence = 0.05   # Lowered from 0.40
        self.state_confidence_margin = 0.15

        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.processor_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.capture_thread.start()
        self.processor_thread.start()
        print("[Camera] ✓ Camera initialized with updated fine logic")

    # ================= CAPTURE =================
    def _capture_loop(self):
        retry_count = 0
        max_retries = 5
        
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                retry_count += 1
                if retry_count > max_retries:
                    print("[Camera] Max retries reached. Waiting before retry...")
                    time.sleep(2)
                    retry_count = 0
                print(f"[Camera] Camera not opened in capture loop (retry {retry_count}/{max_retries}).")
                time.sleep(0.5)
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                print("[Camera] Failed to read frame from camera.")
                time.sleep(0.5)
                retry_count += 1
                continue
            
            retry_count = 0  # Reset on successful read

            # Always keep only the latest frame in the queue (overwrite old ones)
            while not self.frame_queue.empty():
                try:
                    self.frame_queue.get_nowait()
                except:
                    break
            self.frame_queue.put(frame)
            self.latest_frame = frame
            time.sleep(0.005)  # ~200 FPS capture rate, let processing handle speed

    # ================= PROCESS =================
    def _process_loop(self):
        while self.running:

            try:
                frame = self.frame_queue.get(timeout=1)
            except:
                continue

            self.frame_count += 1

            # Run detection (lowered conf for better recall during debugging)
            results = self.model(frame, conf=0.05, verbose=False)[0]

            annotated = frame.copy()

            helmet_count = 0  # Count helmets (class 1)
            head_count = 0    # Count heads (class 0)
            non_helmet_count = 0  # Count any class that is not helmet
            helmet_confidences = []
            head_confidences = []
            
            # Debug: Log detections every 30 frames
            if self.frame_count % self.debug_frame_interval == 0:
                print(f"[Frame {self.frame_count}] Found {len(results.boxes)} detections")

            # First pass: count helmet, head, and other non-helmet classes, and store confidences
            for box in results.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0]) if hasattr(box, 'conf') else 1.0
                if cls == 1:
                    helmet_count += 1
                    helmet_confidences.append(conf)
                else:
                    non_helmet_count += 1
                    if cls == 0:
                        head_count += 1
                        head_confidences.append(conf)

            best_helmet_conf = max(helmet_confidences) if helmet_confidences else 0.0
            best_head_conf = max(head_confidences) if head_confidences else 0.0

            # If a helmet is detected confidently, treat as safe.
            # If no helmet is detected but any other object is found, treat as violation.
            if helmet_count > 0 and best_helmet_conf >= self.helmet_min_confidence:
                frame_state = "safe"
            elif non_helmet_count > 0:
                frame_state = "violation"
            else:
                frame_state = "unknown"
            
            if self.frame_count % self.debug_frame_interval == 0 and len(results.boxes) > 0:
                msg = f"[Camera] Frame {self.frame_count}: helmet_count={helmet_count}, non_helmet_count={non_helmet_count}, frame_state={frame_state}"
                print(msg)
                with open('fine_debug.log', 'a', encoding='utf-8') as f:
                    f.write(msg + '\n')

            self.state_history.append(frame_state)

            if len(self.state_history) == self.state_history.maxlen:
                counts = Counter(self.state_history)
                common_state, count = counts.most_common(1)[0]
                if count >= self.state_threshold and common_state != self.current_status:
                    self.current_status = common_state

            display_state = frame_state  # Use immediate frame state for responsive display
            helmet_present = helmet_count > 0 and best_helmet_conf >= self.helmet_min_confidence

            # Second pass: build a filtered list of boxes for the current state only
            filtered_boxes = []
            for box in results.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0]) if hasattr(box, 'conf') else 1.0

                if helmet_present:
                    if cls == 1 and conf >= self.helmet_min_confidence:
                        filtered_boxes.append((box, (0, 255, 0), f"✓ Helmet ({conf:.1%})"))
                else:
                    if cls != 1 and conf >= self.head_min_confidence:
                        filtered_boxes.append((box, (0, 0, 255), f"✗ No Helmet ({conf:.1%})"))

            # Draw only the filtered boxes for the current mode
            for box, color, text in filtered_boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 4)
                label_width = len(text) * 8 + 10
                cv2.rectangle(annotated, (x1, y1 - 35), (x1 + label_width, y1), color, -1)
                cv2.putText(annotated, text, (x1 + 5, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if display_state == "safe":
                cv2.rectangle(annotated, (10, 10), (300, 70), (0, 255, 0), -1)
                cv2.putText(annotated, "✓ SAFE - HELMET DETECTED", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)

                if self.current_status == "safe" and self.last_violation_state:
                    self.last_violation_state = False
                    self.helmet_detections += 1

            elif display_state == "violation":
                cv2.rectangle(annotated, (10, 10), (400, 70), (0, 0, 255), -1)
                cv2.putText(annotated, "✗ VIOLATION - NO HELMET", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)

                if not self.last_violation_state:
                    self.last_violation_state = True

            # Issue fines based on real-time frame_state (not delayed display_state)
            if frame_state == "violation":
                if self.frame_count % self.debug_frame_interval == 0:
                    debug_msg = f"[Camera] Frame {self.frame_count}: frame_state=violation, checking fine (elapsed: {time.time() - self.last_fine_time:.1f}s)"
                    print(debug_msg)
                    with open('fine_debug.log', 'a', encoding='utf-8') as f:
                        f.write(debug_msg + '\n')
                now = time.time()
                if now - self.last_fine_time > self.cooldown:
                    self.last_fine_time = now
                    self.violations += 1
                    fine_record = {
                        "id": len(self.fines) + 1,
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "status": "VIOLATION",
                        "type": "No Helmet Detected"
                    }
                    self.fines.append(fine_record)
                    msg = f"[Camera] FINE ISSUED at {time.strftime('%H:%M:%S')} - No helmet detected"
                    print(msg)
                    with open('fine_debug.log', 'a', encoding='utf-8') as f:
                        f.write(msg + '\n')

            # ================= OUTPUT =================
            if self.result_queue.full():
                try:
                    self.result_queue.get_nowait()
                except:
                    pass

            self.result_queue.put(annotated)

    # ================= GET FRAME =================
    def get_frame(self):
        # First try to get processed frame from result queue
        try:
            frame = self.result_queue.get_nowait()
            if frame is not None:
                return frame, None
        except Exception as e:
            pass  # Result queue empty, try frame queue
        
        # Then try to get raw frame from capture queue
        try:
            frame = self.frame_queue.get_nowait()
            if frame is not None:
                return frame, None
        except Exception as e:
            pass  # Frame queue empty
        
        # If both queues are empty, try to get the latest stored frame
        if self.latest_frame is not None:
            return self.latest_frame, None
        
        # If camera is not available, return a placeholder frame
        if self.cap is None or not self.cap.isOpened():
            print("[Camera] Returning placeholder frame (camera not available)")
        return self._black_frame(), None

    def _black_frame(self):
        # Return a black image of the expected size
        return np.zeros((480, 640, 3), dtype=np.uint8)

    # ================= STATS =================
    def get_fines(self):
        return self.fines

    def get_stats(self):
        return {
            "total_fines": len(self.fines),
            "helmet_detections": self.helmet_detections,
            "violations": self.violations
        }

    def release(self):
        self.running = False
        if hasattr(self, 'capture_thread') and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2)
        if hasattr(self, 'processor_thread') and self.processor_thread.is_alive():
            self.processor_thread.join(timeout=2)
        if self.cap:
            self.cap.release()

    def is_ready(self):
        return self.running and self.cap is not None and self.cap.isOpened()

    def issue_manual_fine(self):
        now = time.time()
        if now - self.last_fine_time > self.cooldown:
            self.last_fine_time = now
            self.fines.append({
                "id": len(self.fines) + 1,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "status": "VIOLATION"
            })
            return True
        return False


# ================= GLOBAL INSTANCE =================
_camera = None

def get_camera():
    global _camera
    if _camera is None:
        print("[get_camera] Creating new Camera instance.")
        _camera = Camera()

    if _camera.cap is None or not _camera.cap.isOpened():
        print("[get_camera] Camera not opened, re-initializing.")
        try:
            _camera.release()
        except Exception as e:
            print(f"[get_camera] Exception during release: {e}")
        _camera = Camera()

    return _camera


def release_camera():
    global _camera
    if _camera is not None:
        try:
            _camera.release()
        except Exception as e:
            print(f"[release_camera] Exception during release: {e}")
        _camera = None
from pathlib import Path
path = Path(r'C:\Users\hsarv\OneDrive\Desktop\testing (3)\testing\testing\camera.py')
text = path.read_text(encoding='utf-8')
old = '''            best_helmet_conf = max(helmet_confidences) if helmet_confidences else 0.0
            best_head_conf = max(head_confidences) if head_confidences else 0.0

            # Second pass: draw boxes based on priority
            # Priority: if helmet exists, draw ONLY helmets (green). Otherwise draw heads (red).
            for box in results.boxes:
                cls = int(box.cls[0])
                label = self.class_names[cls]
                conf = float(box.conf[0]) if hasattr(box, 'conf') else 1.0
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Log detections for debugging
                if self.frame_count % self.debug_frame_interval == 0:
                    print(f"  - Class {cls}: '{label}', Conf: {conf:.2f}")

                # Only draw if this box matches the priority detection
                # If helmets exist, draw ONLY helmet boxes (class 1)
                # If no helmets, only draw head boxes (class 0)
                if helmet_count > 0 and cls == 1:
                    # Drawing helmets when helmet is detected
                    color = (0, 255, 0)  # GREEN for helmet
                    text = f"✓ Helmet ({conf:.1%})"
                elif helmet_count == 0 and cls == 0:
                    # Drawing heads ONLY when no helmet is present
                    color = (0, 0, 255)  # RED for no helmet
                    text = f"✗ No Helmet ({conf:.1%})"
                else:
                    # Skip: don't draw this box
                    continue

                # Draw box with thicker line and background
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 4)
                
                # Draw label background
                label_width = len(text) * 8 + 10
                cv2.rectangle(annotated, (x1, y1 - 35), (x1 + label_width, y1), color, -1)
                cv2.putText(annotated, text, (x1 + 5, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Determine frame-level state based on helmet/head counts
            if helmet_count > 0:
                frame_state = "safe"
            elif head_count > 0:
                frame_state = "violation"
            else:
                frame_state = "unknown"

            if best_helmet_conf >= self.helmet_min_confidence or best_head_conf >= self.head_min_confidence:
                if best_helmet_conf >= self.helmet_min_confidence and best_helmet_conf >= best_head_conf + self.state_confidence_margin:
                    frame_state = "safe"
                elif best_head_conf >= self.head_min_confidence and best_head_conf >= best_helmet_conf + self.state_confidence_margin:
                    frame_state = "violation"
                else:
                    frame_state = "unknown"
            else:
                frame_state = "unknown"
'''
new = '''            best_helmet_conf = max(helmet_confidences) if helmet_confidences else 0.0
            best_head_conf = max(head_confidences) if head_confidences else 0.0

            if best_helmet_conf >= self.helmet_min_confidence or best_head_conf >= self.head_min_confidence:
                if best_helmet_conf >= self.helmet_min_confidence and best_helmet_conf >= best_head_conf + self.state_confidence_margin:
                    frame_state = "safe"
                elif best_head_conf >= self.head_min_confidence and best_head_conf >= best_helmet_conf + self.state_confidence_margin:
                    frame_state = "violation"
                else:
                    frame_state = "unknown"
            else:
                frame_state = "unknown"

            self.state_history.append(frame_state)

            if len(self.state_history) == self.state_history.maxlen:
                counts = Counter(self.state_history)
                common_state, count = counts.most_common(1)[0]
                if count >= self.state_threshold and common_state != self.current_status:
                    self.current_status = common_state

            display_state = self.current_status if self.current_status != "unknown" else frame_state

            # Second pass: draw boxes based on display_state
            for box in results.boxes:
                cls = int(box.cls[0])
                label = self.class_names[cls]
                conf = float(box.conf[0]) if hasattr(box, 'conf') else 1.0
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                if self.frame_count % self.debug_frame_interval == 0:
                    print(f"  - Class {cls}: '{label}', Conf: {conf:.2f}")

                if display_state == "safe" and cls == 1:
                    color = (0, 255, 0)
                    text = f"✓ Helmet ({conf:.1%})"
                elif display_state == "violation" and cls == 0:
                    color = (0, 0, 255)
                    text = f"✗ No Helmet ({conf:.1%})"
                else:
                    continue

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 4)
                label_width = len(text) * 8 + 10
                cv2.rectangle(annotated, (x1, y1 - 35), (x1 + label_width, y1), color, -1)
                cv2.putText(annotated, text, (x1 + 5, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
'''
if old not in text:
    raise ValueError('Old block not found')
text = text.replace(old, new)
path.write_text(text, encoding='utf-8')
print('patched')

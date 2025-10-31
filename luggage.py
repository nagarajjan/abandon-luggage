import cv2
import time
from ultralytics import YOLO
import supervision as sv
import numpy as np
from playsound import playsound
import threading

# Load a pretrained YOLO model (e.g., 'yolov8n.pt')
model = YOLO('yolov8n.pt')

# Define the classes for 'person' and 'luggage' (COCO dataset indices)
PERSON_CLASS_ID = 0
BAG_CLASS_IDS = [24, 25, 26, 27, 28, 29, 30, 31, 32, 33] # e.g., backpack, handbag, suitcase, etc. (check COCO index list for accuracy)

# Dictionary to store tracking information for all luggage
unattended_bags = {}
UNATTENDED_WARN_THRESHOLD = 20  # seconds for yellow box
UNATTENDED_ALARM_THRESHOLD = 30 # seconds for red box and alarm
OWNERSHIP_RADIUS = 100          # pixels (adjust based on camera view)
ALARM_SOUND_FILE = 'alarm.mp3'  # Ensure you have this file in the directory

def is_near(person_box, bag_box, radius):
    """Checks proximity between centers of person and bag bounding boxes."""
    # (x_min, y_min, x_max, y_max) format for boxes from supervision
    person_center = ((person_box[0] + person_box[2]) // 2, (person_box[1] + person_box[3]) // 2)
    bag_center = ((bag_box[0] + bag_box[2]) // 2, (bag_box[1] + bag_box[3]) // 2)
    distance = np.sqrt((person_center[0] - bag_center[0])**2 + (person_center[1] - bag_center[1])**2)
    return distance < radius

def sound_alarm():
    """Plays the alarm sound in a separate thread to avoid blocking."""
    playsound(ALARM_SOUND_FILE)

# Use a sample video (replace with your video file or '0' for webcam)
video_path = 'sample_video.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Could not open video {video_path}")
    exit()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    results = model(frame, verbose=False)
    detections = sv.Detections.from_ultralytics(results[0])

    people = detections[detections.class_id == PERSON_CLASS_ID]
    bags = detections[np.isin(detections.class_id, BAG_CLASS_IDS)]

    current_time = time.time()
    
    # In a real system, you would use persistent tracking IDs here
    # For this example, we associate bags by their current frame index which is a limitation
    current_frame_bags_map = {} 
    for i in range(len(bags.xyxy)):
        current_frame_bags_map[f"bag_{i}"] = bags.xyxy[i]

    # Update tracking logic
    for bag_id, bag_box in current_frame_bags_map.items():
        person_nearby = any(is_near(person_box, bag_box, OWNERSHIP_RADIUS) for person_box in people.xyxy)

        if not person_nearby:
            if bag_id not in unattended_bags:
                unattended_bags[bag_id] = {'start_time': current_time, 'alert_level': 'none'}
            else:
                elapsed_time = current_time - unattended_bags[bag_id]['start_time']
                
                # Visual Warnings
                if elapsed_time > UNATTENDED_ALARM_THRESHOLD:
                    # Red Box and Alarm
                    color = (0, 0, 255) # Red (B, G, R)
                    label = f"ALERT! {int(elapsed_time)}s"
                    if unattended_bags[bag_id]['alert_level'] != 'alarm':
                        # Play sound once when alarm threshold is crossed
                        threading.Thread(target=sound_alarm).start()
                        unattended_bags[bag_id]['alert_level'] = 'alarm'
                elif elapsed_time > UNATTENDED_WARN_THRESHOLD:
                    # Yellow Box
                    color = (0, 255, 255) # Yellow
                    label = f"WARNING: {int(elapsed_time)}s"
                    unattended_bags[bag_id]['alert_level'] = 'warning'
                else:
                    color = (0, 255, 0) # Green (pre-warning)
                    label = f"Safe: {int(elapsed_time)}s"

                # Draw the box and text
                cv2.rectangle(frame, (int(bag_box[0]), int(bag_box[1])), (int(bag_box[2]), int(bag_box[3])), color, 3)
                cv2.putText(frame, label, (int(bag_box[0]), int(bag_box[1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        else:
            # Person is nearby, reset status if previously flagged
            if bag_id in unattended_bags:
                del unattended_bags[bag_id]

    cv2.imshow("Unattended Luggage Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

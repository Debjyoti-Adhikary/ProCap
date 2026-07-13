import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import uuid

class ObjectProminence:
    def __init__(self, detector):
        self.detector = detector
        self.object_data = defaultdict(lambda: {
            'appearances': [],
            'presence': 0,
            'centroids': [],
            'dynamics': [],
            'first_seen': None,
            'last_seen': None,
            'class_label': None
        })
        self.tracked_objects = {}  # maps object uuid to last centroid

    def compute_centroid(self, box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def compute_distance(self, c1, c2):
        return np.linalg.norm(np.array(c1) - np.array(c2))

    def format_time(self, frame_index, fps):
        if fps <= 0:
            return "00:00"
        seconds = int(frame_index / fps)
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def match_or_create_object(self, cls, centroid, threshold=50):
        matched_id = None
        for obj_id, last_centroid in self.tracked_objects.items():
            if obj_id.startswith(cls):
                if self.compute_distance(centroid, last_centroid) < threshold:
                    matched_id = obj_id
                    break
        if matched_id is None:
            matched_id = f"{cls}_{uuid.uuid4().hex[:6]}"
        self.tracked_objects[matched_id] = centroid
        return matched_id

    def process_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_area = frame_width * frame_height
        d_max = np.sqrt(frame_width**2 + frame_height**2)

        frame_index = 0 

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = self.detector(frame, verbose=False)[0]
            objects_in_frame = {}

            for i, box in enumerate(results.boxes.xyxy.cpu().numpy()):
                cls = int(results.boxes.cls[i].item())
                x1, y1, x2, y2 = box
                centroid = self.compute_centroid((x1, y1, x2, y2))
                obj_id = self.match_or_create_object(str(cls), centroid)

                obj_area = (x2 - x1) * (y2 - y1)
                appearance_score = obj_area / frame_area

                self.object_data[obj_id]['appearances'].append(appearance_score)
                self.object_data[obj_id]['presence'] += 1
                self.object_data[obj_id]['class_label'] = results.names[cls]

                if self.object_data[obj_id]['first_seen'] is None:
                    self.object_data[obj_id]['first_seen'] = frame_index
                self.object_data[obj_id]['last_seen'] = frame_index

                self.object_data[obj_id]['centroids'].append((frame_index, centroid))
                objects_in_frame[obj_id] = centroid

            for obj_id, centroid in objects_in_frame.items():
                dynamic_sum = 0
                count = 0
                for other_id, other_centroid in objects_in_frame.items():
                    if obj_id != other_id:
                        dynamic_sum += self.compute_distance(centroid, other_centroid)
                        count += 1
                if count > 0:
                    normalized_dynamic = dynamic_sum / (count * d_max)
                else:
                    normalized_dynamic = 0
                self.object_data[obj_id]['dynamics'].append(normalized_dynamic)

            frame_index += 1

        cap.release()
        if total_frames <= 0 and frame_index > 0:
            total_frames = frame_index
        return self.compute_prominence(total_frames, fps)

    def compute_prominence(self, total_frames, fps):
        prominence_scores = []

        for obj_id, data in self.object_data.items():
            A = np.mean(data['appearances']) if data['appearances'] else 0
            P = data['presence'] / total_frames if total_frames > 0 else 0
            D = np.mean(data['dynamics'])/total_frames if (data['dynamics'] and total_frames > 0) else 0

            prominence = A * (P + D - P * D)
            start_time = self.format_time(data['first_seen'], fps)
            end_time = self.format_time(data['last_seen'], fps)

            prominence_scores.append({
                'object_id': obj_id,
                'class_label': data['class_label'],
                'appearance': round(A, 4),
                'persistence': round(P, 4),
                'dynamics': round(D, 4),
                'prominence': round(prominence, 4),
                'start_time': start_time,
                'end_time': end_time
            })

        return sorted(prominence_scores, key=lambda x: x['prominence'], reverse=True)

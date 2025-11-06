
    # Newer Ultralytics releases (>=8.3)
from ultralytics import YOLO

import cv2
import numpy as np


class YoloSignatureDetector:
    def __init__(self, model_path: str):
        try:
            self.model = YOLO(model_path)
            print(f"✅ YOLOv8 model loaded from: {model_path}")
        except Exception as e:
            print(f"❌ Failed to load YOLOv8 model: {e}")
            self.model = None

    def detect_signature(self, img):
        """
        Takes a cv2 image and returns cropped signature region(s).
        Returns a list of cropped numpy arrays.
        """
        if self.model is None:
            print("❌ Model not loaded.")
            return []

        results = self.model.predict(source=img, verbose=False)
        cropped_signatures = []

        # Some YOLO versions return list, others return single object
        result_list = results if isinstance(results, list) else [results]

        for r in result_list:
            if getattr(r, "boxes", None) is None or r.boxes.data is None:
                continue

            boxes = r.boxes.xyxy if hasattr(r.boxes, "xyxy") else np.array([])
            if boxes is None or len(boxes) == 0:
                continue

            # Convert tensor -> numpy safely
            if hasattr(boxes, "cpu"):
                boxes = boxes.cpu().numpy()
            else:
                boxes = np.array(boxes)

            for box in boxes:
                x1, y1, x2, y2 = map(int, box[:4])
                cropped = img[y1:y2, x1:x2]
                if cropped.size > 0:
                    cropped_signatures.append(cropped)

        return cropped_signatures

    def get_detected_boxes(self, img):
        """
        Runs YOLO detection and returns list of bounding boxes [(x1, y1, x2, y2)].
        """
        if self.model is None:
            print("❌ Model not loaded.")
            return []

        try:
            results = self.model.predict(source=img, verbose=False)
            boxes = []

            result_list = results if isinstance(results, list) else [results]

            for r in result_list:
                if getattr(r, "boxes", None) is None or r.boxes.data is None:
                    continue

                xyxy = r.boxes.xyxy if hasattr(r.boxes, "xyxy") else np.array([])
                if hasattr(xyxy, "cpu"):
                    xyxy = xyxy.cpu().numpy()
                else:
                    xyxy = np.array(xyxy)

                for box in xyxy:
                    boxes.append(tuple(map(float, box[:4])))

            return boxes

        except Exception as e:
            print(f"❌ Error in get_detected_boxes: {e}")
            return []
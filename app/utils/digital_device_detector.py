from ultralytics import YOLO
import cv2

class DigitalDeviceDetector:
    def __init__(self):
        # Load pretrained YOLOv8m model from HuggingFace
        self.model = YOLO("keremberke/yolov8m-electronic-devices")
        print("✅ Digital Device model loaded successfully.")

        # Relevant class names for detection
        self.device_classes = [
            "cell phone", "mobile phone", "laptop", "computer", "monitor", "tv", "screen"
        ]

    def contains_digital_device(self, img, conf_threshold=0.3):
        """
        Returns True if any digital device (mobile, laptop, screen) is detected.
        """
        results = self.model.predict(source=img, conf=conf_threshold, verbose=False)
        for r in results:
            if getattr(r, "boxes", None) is not None:
                names = self.model.names
                for box in r.boxes:
                    cls_id = int(box.cls)
                    label = names.get(cls_id, "")
                    if any(k in label.lower() for k in self.device_classes):
                        print(f"⚠️ Digital device detected: {label}")
                        return True
        return False
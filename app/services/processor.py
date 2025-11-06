import cv2
import numpy as np
import traceback
from PIL import Image
from app.core.config import settings
from app.logging_config import get_logger
from app.utils.yolo_signature_detector import YoloSignatureDetector
# from app.utils.digital_device_detector import DigitalDeviceDetector
from ultralytics import YOLO

# device_detector = DigitalDeviceDetector()
logger = get_logger("processor")

logger.info("Loading YOLOv8 model for signature detection...")

yolo_model = YoloSignatureDetector("/Users/Shubhansh/Documents/office_Projects/signature-capture/backend/app/ML_models/best_yolo_signature.pt")

logger.info("YOLOv8 model loaded successfully.")

# -------------------------------------------------
# Load Pretrained YOLOv8 for Digital Device Detection
# -------------------------------------------------
try:
    logger.info("Loading YOLOv8 (COCO) model for digital device detection...")
    device_model = YOLO("/Users/Shubhansh/Documents/office_Projects/signature-capture/backend/app/ML_models/yolov8n.pt")  # COCO pretrained model
    logger.info("Digital device detection model loaded successfully.")
except Exception as e:
    logger.error(f"❌ Failed to load digital device model: {e}")
    device_model = None
# -------------------------------------------------
# Helper: Read Image Safely
# -------------------------------------------------
def read_image(path: str):
    """Reads an image from the given path and returns a cv2 image object."""
    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("cv2.imdecode returned None")
        return img
    except Exception as e:
        logger.error(f"Error reading image from path {path}: {e}")
        return None
def is_ruled_paper(img, debug_path=None):
    """
    Detects if image background has horizontal lines (ruled paper).
    Returns True if ruled paper is detected.
    """
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blur, 50, 150, apertureSize=3)

        # Detect straight lines
        lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)
        if lines is None:
            return False

        # Count near-horizontal lines
        horizontal_count = 0
        for rho, theta in lines[:, 0]:
            angle = np.degrees(theta)
            if 80 < angle < 100:  # near-horizontal lines
                horizontal_count += 1

        # Optional: save debug image to visualize lines
        if debug_path:
            dbg = img.copy()
            if lines is not None:
                for rho, theta in lines[:, 0]:
                    a, b = np.cos(theta), np.sin(theta)
                    x0, y0 = a * rho, b * rho
                    x1 = int(x0 + 1000 * (-b))
                    y1 = int(y0 + 1000 * (a))
                    x2 = int(x0 - 1000 * (-b))
                    y2 = int(y0 - 1000 * (a))
                    cv2.line(dbg, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.imwrite(debug_path, dbg)

        logger.info(f"Detected {horizontal_count} horizontal lines.")
        return horizontal_count > 5  # threshold for ruled paper

    except Exception as e:
        logger.error(f"Error detecting ruled paper: {e}")
        return False

def has_regular_shape(img, debug_path=None):
    """
    Detects if image has large regular geometric shapes like circle, square, triangle, etc.
    Returns True if such a shape is detected.
    """
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                       cv2.THRESH_BINARY_INV, 11, 4)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        shape_detected = False
        debug_img = img.copy()

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 800:  # skip small noise / handwriting strokes
                continue

            # Approximate contour shape
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
            vertices = len(approx)

            # Identify simple shapes by vertex count
            if vertices == 3:
                shape = "triangle"
            elif 4 <= vertices <= 5:
                shape = "rectangle"
            elif vertices > 5:
                # Check circularity
                circularity = 4 * np.pi * area / (perimeter ** 2)
                if 0.7 < circularity < 1.2:
                    shape = "circle"
                else:
                    continue
            else:
                continue

            # If large shape detected, flag it
            if area > (0.05 * img.shape[0] * img.shape[1]):  # large relative to image
                cv2.drawContours(debug_img, [approx], -1, (0, 0, 255), 2)
                logger.warning(f"⚠️ Detected geometric shape: {shape} (area={area})")
                shape_detected = True

        if debug_path:
            cv2.imwrite(debug_path, debug_img)

        return shape_detected

    except Exception as e:
        logger.error(f"Error detecting regular shapes: {e}")
        return False
    

def contains_digital_device(img, threshold=0.4, debug_path=None):
    """
    Detects if a digital device (phone, laptop, tv, monitor) is visible in the image.
    Uses pretrained YOLOv8 COCO model.
    Returns True if a device is detected.
    """
    try:
        if device_model is None:
            logger.warning("Device model not loaded.")
            return False

        results = device_model.predict(source=img, conf=threshold, verbose=False)
        ALLOWED_CLASSES = ["cell phone", "laptop", "tv", "monitor"]

        detected_devices = []

        for r in results:
            if getattr(r, "boxes", None) and hasattr(r.boxes, "cls"):
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)
                names = device_model.names
                detected = [names[int(c)] for c in cls_ids if int(c) in names]
                detected_devices.extend(detected)

        # Optional visualization
        if debug_path and len(detected_devices) > 0:
            annotated = results[0].plot()
            cv2.imwrite(debug_path, annotated)

        if any(cls in ALLOWED_CLASSES for cls in detected_devices):
            logger.warning(f"⚠️ Digital device(s) detected: {detected_devices}")
            return True

        return False

    except Exception as e:
        logger.error(f"Error detecting digital devices: {e}")
        return False

def validate_signature_distance(detections, max_gap_ratio=1.5):
    """
    Validates distance between multiple detected signatures.
    detections: list of bounding boxes [(x1, y1, x2, y2), ...]
    max_gap_ratio: allowable distance relative to average width
    """
    if len(detections) <= 1:
        return {"valid": True}

    # Sort by x (left to right)
    detections = sorted(detections, key=lambda b: b[0])
    widths = [b[2] - b[0] for b in detections]
    avg_width = np.mean(widths)

    # Calculate gap between consecutive boxes
    gaps = [detections[i+1][0] - detections[i][2] for i in range(len(detections)-1)]
    max_gap = max(gaps)

    if max_gap > max_gap_ratio * avg_width:
        return {"valid": False, "reason": f"Gap too large: {max_gap:.1f}px > {max_gap_ratio*avg_width:.1f}px"}
    
    return {"valid": True}

def is_digital_screen_capture(img, debug_path=None):
    """
    Detects if an image is likely a photo of a digital screen (mobile/laptop).
    Uses frequency (FFT) and brightness pattern analysis.
    Returns True if digital screen is suspected.
    """
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (512, 512))  # normalize size for frequency detection

        # --- FFT Transform ---
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)

        # Detect repetitive peaks (Moiré or pixel grid)
        rows, cols = magnitude_spectrum.shape
        crow, ccol = rows // 2, cols // 2
        region = magnitude_spectrum[crow-40:crow+40, ccol-40:ccol+40]
        avg_intensity = np.mean(region)
        overall_avg = np.mean(magnitude_spectrum)

        pattern_ratio = avg_intensity / (overall_avg + 1e-5)

        # --- Reflection detection ---
        bright = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY)[1]
        bright_ratio = np.sum(bright > 0) / bright.size

        # Optional visualization
        if debug_path:
            cv2.imwrite(debug_path, cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX))

        logger.info(f"FFT pattern ratio={pattern_ratio:.2f}, Bright ratio={bright_ratio:.4f}")

        # Thresholds (tuned from testing)
        if pattern_ratio > 1.8 or bright_ratio > 0.08:
            logger.warning("⚠️ Possible digital device detected (screen photo).")
            return True

        return False

    except Exception as e:
        logger.error(f"Error detecting digital device: {e}")
        return False

# -------------------------------------------------
# Core: Process Image for Signature Detection
# -------------------------------------------------
def process_image(path: str):
    try:
        img = read_image(path)
        if img is None:
            return {"pass": False, "reasons": ["IMAGE_READ_FAILURE"]}

        logger.info(f"Image loaded successfully from {path} | Shape: {img.shape}")


        # Step 4: Detect digital device (screen/mobile/laptop)
        if contains_digital_device(img, debug_path="debug_device_detected.png"):
            logger.warning("❌ Digital device detected in the image. Rejecting.")
            return {"pass": False, "reasons": ["DIGITAL_DEVICE_DETECTED"]}
        
        # # Step 4: Digital Device Detection (validation)
        # if device_detector.contains_digital_device(img):
        #     logger.warning("❌ Digital device detected — rejecting upload.")
        #     return {"pass": False, "reasons": ["DIGITAL_DEVICE_DETECTED"]}

         #🚫 Check for ruled paper
        # Step 1.1: Check if the paper is ruled
        if is_ruled_paper(img, debug_path="debug_ruled_detected.png"):
            logger.warning("❌ Ruled paper detected. Rejecting image.")
            return {"pass": False, "reasons": ["RULED_PAPER_DETECTED"]}

        if yolo_model is None:
            return {"pass": False, "reasons": ["MODEL_NOT_LOADED"]}

        # Step 2: Detect Signature(s) using YOLOv8
        logger.info("Running YOLOv8 model detection...")

        cropped_signatures = yolo_model.detect_signature(img)

        if not cropped_signatures:
            return {"pass": False, "reasons": ["NO_SIGNATURE_DETECTED"]}

        # Extract bounding boxes [(x1, y1, x2, y2)] from YOLO
        boxes = yolo_model.get_detected_boxes(img)
        logger.info(f"Detected {len(boxes)} bounding boxes for signature(s).")

        # Step 2.1: Validate spacing between multiple detected signatures
        distance_check = validate_signature_distance(boxes, max_gap_ratio=1.5)
        if not distance_check["valid"]:
            logger.warning(f"❌ Signature parts too far apart: {distance_check['reason']}")
            return {"pass": False, "reasons": ["SIGNATURE_PARTS_TOO_FAR", distance_check["reason"]]}
        
        
        # Step 4: Digital Device Detection (validation)
        # if device_detector.contains_digital_device(img):
        #     logger.warning("❌ Digital device detected — rejecting upload.")
        #     return {"pass": False, "reasons": ["DIGITAL_DEVICE_DETECTED"]}       
        
        cropped = cropped_signatures[0]
        
        
        # Step 3: Check for regular geometric shapes
        if has_regular_shape(cropped, debug_path="debug_shapes_detected.png"):
            logger.warning("❌ Regular geometric shape detected with signature.")
            return {"pass": False, "reasons": ["REGULAR_SHAPE_DETECTED"]}

        # Step 4: Detect digital device (screen/mobile/laptop)
        if contains_digital_device(img, debug_path="debug_device_detected.png"):
            logger.warning("❌ Digital device detected in the image. Rejecting.")
            return {"pass": False, "reasons": ["DIGITAL_DEVICE_DETECTED"]}

        is_success, buffer = cv2.imencode(".png", cropped)
        if not is_success:
            return {"pass": False, "reasons": ["ENCODING_FAILURE"]}

        png_bytes = buffer.tobytes()
        logger.info(f"✅ Signature successfully detected and cropped. Found {len(cropped_signatures)} region(s).")

        return {"pass": True, "reasons": [], "processed_bytes": png_bytes}

    except Exception as e:
        logger.error(f"❌ Exception in process_image: {e}")
        logger.error(traceback.format_exc())
        return {"pass": False, "reasons": ["EXCEPTION_OCCURRED", str(e)]}
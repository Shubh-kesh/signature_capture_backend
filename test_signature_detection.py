import cv2
import numpy as np
import torch
from pathlib import Path
from app.utils.u2netp import U2NETP  # Ensure this file exists in app/utils/
from app.utils.signature_detector_bkp import U2NetWrapper  # ✅ Wrapper class for easier use

# ====== CONFIG ======
TEST_IMAGE_PATH = "sample_signature.jpg"  # <-- Change this to your test image
MODEL_PATH = "app/utils/u2netp.pth"       # <-- Make sure the file is here

# ====== STEP 1: Validate Files ======
if not Path(MODEL_PATH).exists():
    print(f"[ERROR] Model not found at {MODEL_PATH}")
    print("Please download U2NETP weights from a trusted mirror or HuggingFace source.")
    exit(1)

img = cv2.imread(TEST_IMAGE_PATH)
if img is None:
    print(f"[ERROR] Could not read image at {TEST_IMAGE_PATH}")
    exit(1)

# ====== STEP 2: Load Model ======
print("[INFO] Loading U²-NetP model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
u2 = U2NetWrapper(MODEL_PATH, device=device)
print(f"[INFO] Model loaded on {device}.")

# ====== STEP 3: Run Prediction ======
mask = u2.predict_mask(img)

if mask is None or mask.size == 0:
    print("[ERROR] No mask output from model. Check model path or input image.")
    exit(1)

mask = (mask * 255).astype(np.uint8)
print(f"[INFO] Mask shape: {mask.shape}, Non-zero pixels: {np.count_nonzero(mask)}")

# ====== STEP 4: Visualize Results ======
overlay = img.copy()
overlay[mask > 0] = (0, 0, 255)  # Highlight detected signature in red
blended = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)

cv2.imwrite("test_output_mask.png", blended)
cv2.imwrite("test_output_binary.png", mask)
print("[SUCCESS] Results saved:")
print(" - test_output_mask.png (overlay)")
print(" - test_output_binary.png (binary mask)")
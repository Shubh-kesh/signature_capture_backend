from pydantic_settings import BaseSettings
import os

class Settings(BaseSettings):
    STORAGE_PATH: str = os.getenv("STORAGE_PATH", "/Users/Shubhansh/Documents/office_Projects/signature-capture/backend/signatures")  # change for GKE PVC
    MAX_IMAGE_SIZE_BYTES: int = 10 * 1024 * 1024
# Relaxed thresholds for local testing (can be tuned later)
    MIN_PAPER_AREA_FRAC: float = 0.00001   # Accept smaller visible white area (e.g., 3%)
    MIN_SIGNATURE_PIXEL_FRAC: float = 0.0001 # Allow thinner strokes
    MAJOR_COMPONENT_FRAC: float = 0.03      # Accept slightly smaller dominant region
    RULED_LINE_THRESHOLD: int = 8           # Allow faint lines or shadows
    MARGIN_FRAC: float = 0.10               # Keep 10% margin around detected signature
    CALLBACK_URL: str = ""  # optional; configured later
    CALLBACK_RETRY: int = 3

settings = Settings()
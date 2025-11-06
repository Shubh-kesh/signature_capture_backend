from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from app.services.processor import process_image
from app.core.config import settings
from app.logging_config import get_logger
import uuid, os, base64

router = APIRouter()
logger = get_logger("routes_signature")

@router.post("/submit")
async def submit_signature(image: UploadFile = File(...)):
    """
    Endpoint: Accepts an uploaded document image, runs YOLO-based signature detection,
    crops detected signature(s), and returns the cropped image (Base64 encoded).
    """
    print("Received signature submission request.")
    capture_id = str(uuid.uuid4())

    try:
        # -------------------------------------------------
        # Step 1: Read Uploaded Image
        # -------------------------------------------------
        content = await image.read()
        if not content:
            logger.warning(f"{capture_id} - empty upload")
            raise HTTPException(status_code=400, detail={"success": False, "error": "EMPTY_IMAGE"})

        if len(content) > settings.MAX_IMAGE_SIZE_BYTES:
            logger.warning(f"{capture_id} - image too large: {len(content)} bytes")
            raise HTTPException(status_code=400, detail={"success": False, "error": "IMAGE_TOO_LARGE"})

        # -------------------------------------------------
        # Step 2: Save Raw Image
        # -------------------------------------------------
        os.makedirs(settings.STORAGE_PATH, exist_ok=True)
        raw_path = os.path.join(settings.STORAGE_PATH, f"{capture_id}_raw.jpg")

        with open(raw_path, "wb") as f:
            f.write(content)
        logger.info(f"{capture_id} - raw image saved to {raw_path}")

        # -------------------------------------------------
        # Step 3: Process Image (Detect & Crop Signature)
        # -------------------------------------------------
        result = process_image(raw_path)

        if not result.get("pass"):
            reasons = result.get("reasons", ["NO_SIGNATURE_DETECTED"])
            logger.info(f"{capture_id} - signature not detected: {reasons}")
            return JSONResponse(
                status_code=400,
                content={"success": False, "capture_id": capture_id, "error": reasons},
            )

        processed_bytes = result.get("processed_bytes")

        # -------------------------------------------------
        # Step 4: Save Cropped Signature Locally
        # -------------------------------------------------
        processed_path = os.path.join(settings.STORAGE_PATH, f"{capture_id}_cropped.png")
        with open(processed_path, "wb") as f:
            f.write(processed_bytes)
        logger.info(f"{capture_id} - cropped signature saved to {processed_path}")

        # -------------------------------------------------
        # Step 5: Encode Cropped Image to Base64
        # -------------------------------------------------
        b64 = "data:image/png;base64," + base64.b64encode(processed_bytes).decode("utf-8")

        # -------------------------------------------------
        # Step 6: Send Response
        # -------------------------------------------------
        response = {
            "success": True,
            "capture_id": capture_id,
            "cropped_image": b64,
            "message": "Signature detected and cropped successfully ✅",
        }

        return JSONResponse(status_code=200, content=response)

    except HTTPException as he:
        raise he

    except Exception as exc:
        logger.exception(f"{capture_id} - internal error: {exc}")
        raise HTTPException(status_code=500, detail={"success": False, "error": "INTERNAL_ERROR"})
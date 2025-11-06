from PIL import Image
import io, base64

def crop_signature(base64_image: str) -> str:
    """ Dummy crop logic (later use OpenCV / PIL to detect contours). """
    image_data = base64.b64decode(base64_image)
    img = Image.open(io.BytesIO(image_data))
    # For now, return the same image — placeholder
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
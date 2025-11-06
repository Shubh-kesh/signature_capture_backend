def validate_signature(base64_image: str):
    """
    Placeholder validation logic.
    Later we’ll add:
      - Check background is white
      - Check paper edges visible
      - Check no multiple signatures
      - Check clear contrast, etc.
    """
    if not base64_image:
        return False, "Empty image data"
    return True, None
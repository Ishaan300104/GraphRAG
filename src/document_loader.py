"""Turn uploaded documents (PDF / images) into per-page images for visual retrieval.

We keep documents as *images* (never OCR them) because ColQwen retrieves over page
pictures directly, which preserves layout, tables, and figures.
"""

from io import BytesIO

import fitz  # PyMuPDF
from PIL import Image


def pdf_to_images(pdf_bytes: bytes, dpi: int = 150) -> list[Image.Image]:
    """Render each page of a PDF to an image. Input: raw PDF bytes, render DPI. Output: list of page images."""
    images: list[Image.Image] = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            pixmap = page.get_pixmap(dpi=dpi)
            images.append(Image.open(BytesIO(pixmap.tobytes("png"))).convert("RGB"))
    return images


def load_image(image_bytes: bytes) -> list[Image.Image]:
    """Load a single image file as a one-page list. Input: raw image bytes. Output: [PIL image]."""
    return [Image.open(BytesIO(image_bytes)).convert("RGB")]

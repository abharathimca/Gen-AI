"""Image file (scan / photo of a document) -> cleaned image -> OCR text -> chunks.

Install:  pip install opencv-python-headless numpy pytesseract
          + the Tesseract binary (apt install tesseract-ocr / brew install tesseract)
"""
import sys

import cv2
import numpy as np
import pytesseract

def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def upscale_if_small(gray, min_width=1600):
    """Tesseract works best around 300 dpi (~1600-2500 px wide for A4)."""
    h, w = gray.shape
    if w < min_width:
        scale = min_width / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return gray


def denoise(gray):
    return cv2.fastNlMeansDenoising(gray, None, h=15, templateWindowSize=7, searchWindowSize=21)


def binarize(gray):
    """Adaptive threshold handles uneven lighting (phone photos, shadows)."""
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )


def estimate_skew(binary) -> float:
    """Skew angle in degrees (positive = text tilted counter-clockwise)."""
    inv = cv2.bitwise_not(binary)
    pts = cv2.findNonZero(inv)                 # (x, y) points of ink
    if pts is None:
        return 0.0
    angle = cv2.minAreaRect(pts)[-1]
    # OpenCV reports (0, 90] in >= 4.5 and [-90, 0) in older versions: normalise
    while angle > 45:
        angle -= 90
    while angle < -45:
        angle += 90
    return angle


def rotate(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
    # interpolation creates grey pixels; snap back to pure black/white
    return cv2.threshold(out, 127, 255, cv2.THRESH_BINARY)[1]


def preprocess(path: str, deskew=True, save_to: str | None = None):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    gray = upscale_if_small(to_gray(img))
    gray = denoise(gray)
    bw = binarize(gray)
    if deskew:
        angle = estimate_skew(bw)
        if abs(angle) > 0.3:                   # ignore tiny noise
            bw = rotate(bw, angle)
    if save_to:
        cv2.imwrite(save_to, bw)               # inspect what Tesseract sees
    return bw


def ocr(img, lang="eng") -> str:
    # psm 6 = single uniform block; use 3 (auto) for multi-column pages
    return pytesseract.image_to_string(img, lang=lang, config="--oem 1 --psm 6").strip()


def image_to_chunks(path):
    from Chunk_AI import smart_chunk
    text = ocr(preprocess(str(path)))
    chunks, _ = smart_chunk(text, verbose=False)
    return [
        {"text": c, "source": str(path), "chunk_index": i, "method": "image-ocr"}
        for i, c in enumerate(chunks)
    ]

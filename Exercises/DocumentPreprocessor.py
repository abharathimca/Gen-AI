import re
import unicodedata
from collections import Counter
import pymupdf  # PyMuPDF
import pytesseract
from PIL import Image
import io

class DocumentPreprocessor:
    def __init__(self, header_margin=50, footer_margin=50, min_text_length=20):
        """
        :param header_margin: Points from the top of the page to ignore (removes headers).
        :param footer_margin: Points from the bottom of the page to ignore (removes footers/page numbers).
        :param min_text_length: Minimum characters required before triggering OCR fallback.
        """
        self.header_margin = header_margin
        self.footer_margin = footer_margin
        self.min_text_length = min_text_length

    def extract_and_clean(self, pdf_path: str) -> str:
        doc = pymupdf.open(pdf_path)
        raw_pages = []

        for page in doc:
            page_text = self._process_page(page)
            raw_pages.append(page_text)

        # Remove recurring headers/footers that bypassed margin cropping
        cleaned_pages = self._remove_repeated_lines(raw_pages)
        
        # Combine pages and run final text normalization
        full_text = "\n\n".join(cleaned_pages)
        return self._normalize_text(full_text)

    def _process_page(self, page: pymupdf.Page) -> str:
        page_rect = page.rect
        
        # 1. Define bounding box excluding top header and bottom footer areas
        clip_rect = pymupdf.Rect(
            0, 
            self.header_margin, 
            page_rect.width, 
            page_rect.height - self.footer_margin
        )

        # 2. Extract tables separately in Markdown format to preserve structure
        tables_text = []
        tabs = page.find_tables(clip=clip_rect)
        table_bboxes = []
        for tab in tabs:
            tables_text.append(tab.to_markdown())
            table_bboxes.append(pymupdf.Rect(tab.bbox))

        # 3. Extract text blocks (sort=True handles multi-column reading order)
        blocks = page.get_text("blocks", clip=clip_rect, sort=True)
        body_text = []

        for b in blocks:
            # b[6] == 0 indicates a text block (1 indicates an image block)
            if b[6] == 0:
                block_rect = pymupdf.Rect(b[:4])
                # Skip text blocks that overlap with already-extracted tables
                if not any(block_rect.intersects(tb) for tb in table_bboxes):
                    body_text.append(b[4].strip())

        combined_text = "\n".join(body_text + tables_text)

        # 4. OCR Fallback: If extracted text is too short, assume it's a scanned page
        if len(combined_text.strip()) < self.min_text_length:
            combined_text = self._run_ocr(page, clip_rect)

        return combined_text

    def _run_ocr(self, page: pymupdf.Page, clip_rect: pymupdf.Rect) -> str:
        # Render page at 300 DPI for accurate OCR
        pix = page.get_pixmap(dpi=300, clip=clip_rect)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img)

    def _remove_repeated_lines(self, pages: list[str], threshold: float = 0.5) -> list[str]:
        """Removes lines (like watermarks or running titles) that appear on >50% of pages."""
        if len(pages) < 3:
            return pages

        line_counts = Counter()
        for page in pages:
            unique_lines = set(line.strip() for line in page.splitlines() if line.strip())
            line_counts.update(unique_lines)

        min_occurrences = len(pages) * threshold
        boilerplates = {line for line, count in line_counts.items() if count >= min_occurrences}

        cleaned_pages = []
        for page in pages:
            filtered = [line for line in page.splitlines() if line.strip() not in boilerplates]
            cleaned_pages.append("\n".join(filtered))

        return cleaned_pages

    def _normalize_text(self, text: str) -> str:
        # Normalize Unicode characters (fixes ligatures like 'ﬁ' -> 'fi')
        text = unicodedata.normalize("NFKC", text)

        # Fix hyphenated words broken across line endings (e.g., "docu-\nment" -> "document")
        text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)

        # Remove standalone page numbers (e.g., "Page 1 of 10" or isolated digits on a line)
        text = re.sub(r'(?m)^\s*(?:Page\s*)?\d+(?:\s*of\s*\d+)?\s*$', '', text, flags=re.IGNORECASE)

        # Remove non-printable/control characters (keep standard punctuation and newlines)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

        # Collapse multiple spaces/tabs into a single space
        text = re.sub(r'[ \t]+', ' ', text)

        # Collapse 3 or more consecutive newlines into 2 (preserves paragraph breaks for chunking)
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()


    

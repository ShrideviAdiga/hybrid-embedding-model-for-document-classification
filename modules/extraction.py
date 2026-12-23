"""
extraction.py — pulls raw text out of whatever the user uploads.

Supported formats: .pdf, .docx, .doc, .txt, .md, .csv, .xlsx, .xls,
.pptx, .ppt, and images (including scanned / handwritten PDFs) via OCR
if pytesseract + a local Tesseract binary are installed.

Handwritten / scanned PDFs are handled automatically: when pypdf finds
no selectable text on a page, the page is rendered to an image and OCR
is run on it — no user action required.

Every function degrades gracefully: if an optional dependency is
missing, we return a clear message instead of crashing the whole app.
"""
from __future__ import annotations
import io
import os


def get_extension(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def extract_text(filename: str, file_bytes: bytes) -> str:
    """Dispatch to the right extractor based on file extension."""
    ext = get_extension(filename)
    try:
        if ext == "pdf":
            return _extract_pdf(file_bytes)
        if ext in ("docx", "doc"):
            return _extract_docx(file_bytes, ext)
        if ext in ("txt", "md"):
            return _extract_plain_text(file_bytes)
        if ext == "csv":
            return _extract_csv(file_bytes)
        if ext in ("xlsx", "xls"):
            return _extract_excel(file_bytes)
        if ext in ("pptx", "ppt"):
            return _extract_pptx(file_bytes, ext)
        if ext in ("png", "jpg", "jpeg", "webp", "bmp", "tiff"):
            return _extract_image_ocr(file_bytes)
        # Unknown extension — try plain text as a last resort.
        return _extract_plain_text(file_bytes)
    except Exception as exc:  # noqa: BLE001 — surface the error to the UI
        return f"[Could not extract text from '{filename}': {exc}]"


from config import BASE_DIR

_TESSDATA_DIR = BASE_DIR / "data" / "tessdata"
_TESSERACT_EXE: str | None = None


def _get_tesseract_cmd() -> str | None:
    global _TESSERACT_EXE
    if _TESSERACT_EXE is not None:
        return _TESSERACT_EXE
    import shutil
    found = shutil.which("tesseract")
    if found:
        _TESSERACT_EXE = found
        return found
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expanduser(r"~\AppData\Local\Tesseract-OCR\tesseract.exe"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            _TESSERACT_EXE = c
            return c
    return None


def _extract_pdf(data: bytes) -> str:
    """Extract text from a PDF.

    Strategy:
    1. Try pypdf's native text extraction on every page.
    2. For any page that yields no text (scanned / handwritten), extract
       embedded high-res images or render page image and run OCR automatically.
    """
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("pypdf is not installed (pip install pypdf)") from e

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            page_text = (page.extract_text() or "").strip()
        except Exception:
            page_text = ""

        if page_text:
            pages.append(page_text)
        else:
            # No selectable text — try extracting page image / rendering and OCR-ing it.
            ocr_text = _ocr_pdf_page(data, page_num - 1, page)
            if ocr_text:
                pages.append(ocr_text)

    text = "\n".join(pages).strip()
    return text if text else "[No text could be extracted from this PDF.]"


def _ocr_pdf_page(data: bytes, page_index: int, page=None) -> str:
    """Extract page image or render page to run OCR on it."""
    # Attempt 1: extract embedded high-res images directly from page.images (cleanest for scanned/handwritten PDFs)
    try:
        if page is not None and getattr(page, "images", None):
            texts = []
            for img_obj in page.images:
                try:
                    from PIL import Image
                    img = Image.open(io.BytesIO(img_obj.data))
                    txt = _run_tesseract(img)
                    if txt:
                        texts.append(txt)
                except Exception:
                    continue
            if texts:
                return "\n".join(texts).strip()
    except Exception:
        pass

    # Attempt 2: use PyMuPDF (pymupdf / fitz) rendering if available
    try:
        import pymupdf
        doc = pymupdf.open(stream=data, filetype="pdf")
        p = doc.load_page(page_index)
        mat = pymupdf.Matrix(1.5, 1.5)
        pix = p.get_pixmap(matrix=mat, alpha=False)
        from PIL import Image
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        txt = _run_tesseract(img)
        if txt:
            return txt.strip()
    except Exception:
        pass

    # Attempt 3: use pdf2image (poppler-based) if installed
    try:
        from pdf2image import convert_from_bytes  # type: ignore
        images = convert_from_bytes(data, first_page=page_index + 1, last_page=page_index + 1, dpi=150)
        if images:
            txt = _run_tesseract(images[0])
            if txt:
                return txt.strip()
    except Exception:
        pass

    return ""


def _extract_docx(data: bytes, ext: str) -> str:
    if ext == "doc":
        raise RuntimeError(
            "legacy .doc is not supported directly — please convert to .docx"
        )
    try:
        import docx  # python-docx
    except ImportError as e:
        raise RuntimeError("python-docx is not installed (pip install python-docx)") from e
    document = docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts).strip()


def _extract_plain_text(data: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _extract_csv(data: bytes) -> str:
    import pandas as pd
    df = pd.read_csv(io.BytesIO(data), nrows=2000, on_bad_lines="skip")
    return df.to_string(index=False)


def _extract_excel(data: bytes) -> str:
    import pandas as pd
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, nrows=2000)
    parts = []
    for name, df in sheets.items():
        parts.append(f"--- Sheet: {name} ---")
        parts.append(df.to_string(index=False))
    return "\n".join(parts)


def _extract_pptx(data: bytes, ext: str) -> str:
    if ext == "ppt":
        raise RuntimeError(
            "legacy .ppt is not supported directly — please convert to .pptx"
        )
    try:
        from pptx import Presentation
    except ImportError as e:
        raise RuntimeError("python-pptx is not installed (pip install python-pptx)") from e
    prs = Presentation(io.BytesIO(data))
    parts = []
    for i, slide in enumerate(prs.slides, start=1):
        slide_text = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                slide_text.append(shape.text_frame.text)
        parts.append(f"[Slide {i}] " + " ".join(slide_text))
    return "\n".join(parts)


def _extract_image_ocr(data: bytes) -> str:
    """OCR an image file — works for photos of handwritten notes too."""
    try:
        from PIL import Image
    except ImportError as e:
        raise RuntimeError(
            "OCR needs pytesseract + Pillow (pip install pytesseract Pillow) "
            "and a system Tesseract binary (https://github.com/UB-Mannheim/tesseract/wiki)"
        ) from e
    image = Image.open(io.BytesIO(data))
    return _run_tesseract(image)


def _run_tesseract(image) -> str:
    """Run Tesseract on a PIL Image with preprocessing for better accuracy
    on handwritten and low-quality scanned documents.

    Returns an empty string if pytesseract / Tesseract is not installed
    rather than raising — callers treat empty string as "OCR unavailable".
    """
    tess_exe = _get_tesseract_cmd()
    if not tess_exe:
        return ""
    try:
        import pytesseract
        from PIL import Image, ImageFilter, ImageOps
        pytesseract.pytesseract.tesseract_cmd = tess_exe
        if _TESSDATA_DIR.exists():
            os.environ["TESSDATA_PREFIX"] = str(_TESSDATA_DIR)
    except ImportError:
        return ""

    # ── Pre-processing for better handwriting / low-quality scan recognition ──
    try:
        # Convert to grayscale for consistent processing.
        img = image.convert("L")
        # Mild sharpening helps with blurry scans / soft pen strokes.
        img = img.filter(ImageFilter.SHARPEN)
        # Auto-contrast stretches the dynamic range — helps with light pencil.
        img = ImageOps.autocontrast(img, cutoff=2)
        # Scale up small images so Tesseract has more pixels to work with.
        w, h = img.size
        if w < 1800:
            scale = max(1.5, 1800 / w)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    except Exception:
        img = image  # fall back to the original image on any preprocessing error

    # Try multilingual Tesseract; gracefully fall back to English-only.
    # PSM 6 = assume a uniform block of text (best for full pages).
    # PSM 11 = sparse text (good for forms / short handwritten notes).
    configs = [
        ("kan+eng",                 "--psm 6"),
        ("eng+hin+tam+tel+kan+mal", "--psm 6"),
        ("eng",                     "--psm 6"),
        ("eng",                     "--psm 11"),
        ("eng",                     ""),
    ]
    for lang, config in configs:
        try:
            result = pytesseract.image_to_string(img, lang=lang, config=config).strip()
            if result:
                return result
        except Exception:
            continue

    return ""

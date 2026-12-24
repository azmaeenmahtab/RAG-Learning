import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf  # PyMuPDF


def make_doc_id(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()[:12]


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)           # fixes ligatures like ﬁ
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(\w)", r"\1", text)               # join hyphenated breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)         # single newline -> space
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def find_repeated_lines(pages_raw: list[str], threshold: float = 0.5) -> set[str]:
    """Lines that appear on more than `threshold` of pages = likely header/footer."""
    counts = Counter()
    for t in pages_raw:
        for line in set(l.strip() for l in t.splitlines() if l.strip()):
            counts[line] += 1
    min_pages = max(2, int(len(pages_raw) * threshold))
    return {line for line, c in counts.items() if c >= min_pages}


def extract_pdf(path: str | Path, min_chars: int = 30) -> list[dict]:
    path = Path(path)
    doc_id = make_doc_id(path)
    doc = pymupdf.open(path)

    raw_pages = [page.get_text("text") for page in doc]
    repeated = find_repeated_lines(raw_pages) if len(raw_pages) >= 3 else set()

    records = []
    for i, raw in enumerate(raw_pages, start=1):
        lines = [l for l in raw.splitlines() if l.strip() not in repeated]
        text = clean_text("\n".join(lines))
        records.append({
            "doc_id": doc_id,
            "filename": path.name,
            "page": i,
            "text": text,
            "char_count": len(text),
            "likely_scanned": len(text) < min_chars,   # flag, don't OCR yet
        })
    doc.close()
    return records


if __name__ == "__main__":
    for pdf in Path("data").glob("*.pdf"):
        pages = extract_pdf(pdf)
        empty = sum(p["likely_scanned"] for p in pages)
        print(f"\n=== {pdf.name}: {len(pages)} pages, {empty} empty/scanned ===")
        for p in pages[:2]:
            print(f"--- page {p['page']} ({p['char_count']} chars) ---")
            print(p["text"][:500])
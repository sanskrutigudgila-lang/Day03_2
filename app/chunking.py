"""Steps 1-3: data format, chunking, tokenization helpers."""
import io
import re

from pypdf import PdfReader

from .config import CHUNK_OVERLAP, CHUNK_SIZE

_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)        # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(filename: str, data: bytes) -> list[dict]:
    """Normalise a file into [{page, text}] records."""
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        pages = [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
    elif name.endswith((".txt", ".md")):
        pages = [(1, data.decode("utf-8", errors="replace"))]
    else:
        raise ValueError(f"Unsupported file type: {filename}")
    out = [{"page": n, "text": _clean(t)} for n, t in pages]
    return [p for p in out if p["text"]]  # pages without text (e.g. scans) are skipped


def _segments(text: str) -> list[str]:
    """Paragraphs, then sentences, so chunks do not split mid-sentence."""
    segs: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= CHUNK_SIZE:
            segs.append(para)
        else:
            segs.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip())
    return segs


def chunk_text(text: str) -> list[str]:
    chunks: list[str] = []
    cur = ""
    for seg in _segments(text):
        while len(seg) > CHUNK_SIZE:  # very long sentence: hard split
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(seg[:CHUNK_SIZE])
            seg = seg[CHUNK_SIZE - CHUNK_OVERLAP:]
        if cur and len(cur) + 1 + len(seg) > CHUNK_SIZE:
            chunks.append(cur)
            cur = cur[-CHUNK_OVERLAP:].split(" ", 1)[-1] if CHUNK_OVERLAP else ""
        cur = f"{cur} {seg}".strip() if cur else seg
    if cur:
        chunks.append(cur)
    return chunks

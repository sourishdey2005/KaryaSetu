import io
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from pypdf import PdfReader


def extract_resume_text(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return _parse_pdf(content)
    if ext == ".docx":
        return _parse_docx(content)
    if ext == ".doc":
        return _parse_doc(content)

    raise ValueError("Unsupported format. Upload a .pdf, .docx, or .doc resume.")


def _parse_pdf(content: bytes) -> str:
    reader = PdfReader(io.BytesIO(content))
    pages = [page.extract_text() or "" for page in reader.pages[:10]]
    return _clean_text("\n".join(pages))


def _parse_docx(content: bytes) -> str:
    doc = Document(io.BytesIO(content))
    chunks = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                chunks.append(" | ".join(cells))
    return _clean_text("\n".join(chunks))


def _parse_doc(content: bytes) -> str:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "input.doc"
            in_path.write_bytes(content)
            subprocess.run(
                [soffice, "--headless", "--convert-to", "docx", str(in_path), "--outdir", tmpdir],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            out_path = Path(tmpdir) / "input.docx"
            if out_path.exists():
                return _parse_docx(out_path.read_bytes())

    decoded = content.decode("latin-1", errors="ignore")
    blocks = re.findall(r"[A-Za-z0-9@.,:;()\-+/#&%*\s]{8,}", decoded)
    filtered = [b.strip() for b in blocks if len(b.strip().split()) >= 2]
    return _clean_text("\n".join(filtered))


def _clean_text(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()

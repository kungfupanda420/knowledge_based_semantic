import PyPDF2
from typing import List
import re
from config import CHUNK_SIZE, CHUNK_OVERLAP

def extract_text_from_pdf(file_bytes) -> str:
    reader = PyPDF2.PdfReader(file_bytes)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def extract_text_from_txt(file_bytes) -> str:
    return file_bytes.decode("utf-8")

def chunk_text(text: str) -> List[str]:
    # simple paragraph/sentence chunking with overlap
    # first split by double newlines (paragraphs)
    paragraphs = re.split(r'\n\s*\n', text.strip())
    chunks = []
    current_chunk = ""
    for para in paragraphs:
        if len(current_chunk) + len(para) < CHUNK_SIZE:
            current_chunk += para + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            # start new chunk with overlap (last few sentences)
            overlap = current_chunk[-CHUNK_OVERLAP:] if len(current_chunk) > CHUNK_OVERLAP else ""
            current_chunk = overlap + para + "\n\n"
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks
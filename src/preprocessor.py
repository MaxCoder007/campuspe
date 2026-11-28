"""
Text cleaning, PDF extraction, and section extraction module.
"""

import re
import io
from typing import Dict, Any, Optional

try:
    import fitz  # PyMuPDF
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

try:
    import pypdf
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False


def extract_text_from_pdf(pdf_bytes_or_path) -> str:
    """Extract clean text from a PDF file path or file-like buffer."""
    text_content = []
    
    # Try PyMuPDF (fitz) first for fastest and cleanest text extraction
    if HAS_FITZ:
        try:
            if isinstance(pdf_bytes_or_path, (str, bytes)):
                doc = fitz.open(pdf_bytes_or_path) if isinstance(pdf_bytes_or_path, str) else fitz.open(stream=pdf_bytes_or_path, filetype="pdf")
            else:
                doc = fitz.open(stream=pdf_bytes_or_path.read(), filetype="pdf")
            for page in doc:
                text_content.append(page.get_text())
            doc.close()
            combined = "\n".join(text_content).strip()
            if len(combined) > 50:
                return combined
        except Exception:
            pass

    # Fallback to pypdf
    if HAS_PYPDF:
        try:
            reader = pypdf.PdfReader(pdf_bytes_or_path)
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text_content.append(extracted)
            combined = "\n".join(text_content).strip()
            if combined:
                return combined
        except Exception:
            pass

    raise ValueError("Failed to extract text from PDF. Ensure the PDF contains readable text.")


def mask_negations(text: str) -> str:
    """
    Mask phrases expressing absence of experience:
    e.g. 'no experience in web development', 'limited experience with cloud'
    Prevents negation blindness in dense embeddings and skill extractors.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    neg_pattern = r'(?i)\b(?:no|not|neither|nor|without|never|limited|little|lack(?:ing)?)\s+(?:prior|hands-on|professional|practical)?\s*(?:experience|knowledge|exposure|skills?|background)?\s*(?:in|with|of)?\s+[^.!?;\n]+'
    return re.sub(neg_pattern, ' ', text)


def clean_text(text: str) -> str:
    """
    Standardize text:
    - Normalizes unicode quotes, hyphens, and bullet points.
    - Strips noisy HTML tags, URLs, and duplicate punctuation.
    - Normalizes whitespace while preserving sentence boundaries.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Replace special bullet characters and non-breaking spaces
    text = text.replace('\xa0', ' ').replace('\u2022', ' • ').replace('\u2023', ' • ')
    text = text.replace('\u25e6', ' • ').replace('\u2043', ' • ').replace('\u2219', ' • ')
    
    # Standardize quotation marks and hyphens
    text = re.sub(r'[\u2018\u2019]', "'", text)
    text = re.sub(r'[\u201c\u201d]', '"', text)
    text = re.sub(r'[\u2013\u2014]', '-', text)

    # Remove URLs and email addresses to avoid spurious token matches
    text = re.sub(r'https?://\S+|www\.\S+', ' [URL] ', text)
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', ' [EMAIL] ', text)

    # Normalize multiple whitespaces and newlines
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n+', '\n', text)
    return text.strip()


def segment_sections(text: str) -> Dict[str, str]:
    """
    Extract key document sections: summary, experience, education, skills, projects.
    Falls back gracefully if sections are unlabelled.
    """
    sections = {
        'summary': '',
        'skills': '',
        'experience': '',
        'education': '',
        'projects': '',
        'general': text
    }

    # Common section header patterns
    headers = {
        'summary': r'(?:professional\s+summary|career\s+objective|summary|profile|about\s+me)',
        'skills': r'(?:technical\s+skills|core\s+competencies|skills|technologies|tools)',
        'experience': r'(?:work\s+experience|professional\s+experience|employment\s+history|experience)',
        'education': r'(?:education|academic\s+background|qualifications)',
        'projects': r'(?:projects|academic\s+projects|key\s+projects)'
    }

    # Regex to identify headers at line beginnings
    pattern = r'(?im)^(?:[\s•\-\*]*)(?P<header>' + '|'.join(headers.values()) + r')(?:\s*[:\-])?\s*$'
    matches = list(re.finditer(pattern, text))

    if not matches:
        return sections

    for i, match in enumerate(matches):
        matched_hdr = match.group('header').lower()
        start_pos = match.end()
        end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start_pos:end_pos].strip()

        # Map to section key
        for sec_name, sec_regex in headers.items():
            if re.search(sec_regex, matched_hdr):
                sections[sec_name] = content
                break

    return sections

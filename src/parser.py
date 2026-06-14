import pdfplumber
import re

# Function 1: Extract raw text from PDF
# Opens the PDF page by page and returns all text as one string
def extract_text_from_pdf(pdf_path: str) -> str:
    full_text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text += text + "\n"
    return full_text

# Function 2: Clean the raw extracted text
# Removes noise like extra blank lines, broken words, irregular spacing
def clean_text(text: str) -> str:
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'-\n', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = "\n".join(line.strip() for line in text.splitlines())
    return text.strip()

# Function 3: Split cleaned text into chunks — improved version
# Two changes from original:
# 1. Minimum body length raised from 50 to 150 — removes short noise chunks
# 2. Skip sections whose title contains @ or + — removes contact info block
def chunk_document(text: str) -> list[dict]:
    chunks = []
    section_pattern = re.compile(r'\n(?=[A-Z][^\n]{0,60}\n)')
    sections = section_pattern.split(text)

    for section in sections:
        section = section.strip()
        if not section:
            continue

        lines = section.splitlines()
        section_title = lines[0].strip()
        section_body = "\n".join(lines[1:]).strip()

        # skip sections with very little content — noise like headers and table rows
        if len(section_body) < 150:
            continue

        # skip contact info block — title contains email (@) or phone (+)
        if "@" in section_title or "+" in section_title:
            continue

        if "PROJECT" in section_title.upper():
            project_blocks = re.split(r'\n(?=•\s+[A-Z])', section_body)
            for block in project_blocks:
                block = block.strip()
                if not block:
                    continue
                block_lines = block.splitlines()
                project_title = block_lines[0].replace("•", "").strip()
                project_body = " ".join(block_lines[1:]).strip()

                # skip individual project blocks that are too short
                if len(project_body) < 100:
                    continue

                chunks.append({
                    "title": project_title,
                    "section": "Projects",
                    "content": project_body,
                    "full_chunk": f"{project_title}\n{project_body}"
                })
        else:
            chunks.append({
                "title": section_title,
                "section": section_title,
                "content": section_body,
                "full_chunk": f"{section_title}\n{section_body}"
            })

    return chunks

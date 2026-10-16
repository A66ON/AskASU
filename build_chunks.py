import os
import re
import json

EXTRACTED_DIR = "data/extracted"
OUTPUT_PATH = "data/chunks/chunks.jsonl"

CHUNK_SIZE = 1200      # target characters per chunk
CHUNK_OVERLAP = 150    # characters of overlap between consecutive chunks


def clean_text(text):
    """Light normalization of OCR/table-extraction artifacts."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # collapse 3+ blank lines down to a single blank line
    text = re.sub(r"\n{3,}", "\n\n", text)
    # collapse runs of spaces/tabs
    text = re.sub(r"[ \t]{2,}", " ", text)
    # drop trailing whitespace on each line
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Paragraph-aware chunking: greedily pack paragraphs into ~chunk_size
    windows, splitting any single paragraph that's larger than chunk_size on
    its own, and carrying a small character overlap between chunks so a
    fact that spans a boundary isn't orphaned."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""

    def flush():
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            # hard-split an oversized paragraph on whitespace boundaries
            words = para.split(" ")
            piece = ""
            for w in words:
                if len(piece) + len(w) + 1 > chunk_size:
                    if current:
                        current += "\n\n" + piece
                    else:
                        current = piece
                    flush()
                    piece = w
                else:
                    piece = f"{piece} {w}" if piece else w
            if piece:
                para = piece
            else:
                continue

        if not current:
            current = para
        elif len(current) + len(para) + 2 <= chunk_size:
            current += "\n\n" + para
        else:
            flush()
            # start next chunk with overlap tail from the previous chunk
            tail = chunks[-1][-overlap:] if chunks else ""
            current = (tail + "\n\n" + para) if tail else para

    flush()
    return chunks


def build_chunks():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    all_chunks = []
    chunk_id = 0

    for filename in sorted(os.listdir(EXTRACTED_DIR)):
        if not filename.endswith(".json"):
            continue
        with open(os.path.join(EXTRACTED_DIR, filename), encoding="utf-8") as f:
            doc = json.load(f)

        source = doc.get("source", filename)
        for page in doc["pages"]:
            page_num = page["page"]
            text = clean_text(page["text"])
            if not text:
                continue
            for piece in split_into_chunks(text):
                all_chunks.append({
                    "id": f"chunk_{chunk_id:05d}",
                    "source": source,
                    "page": page_num,
                    "text": piece,
                })
                chunk_id += 1

        print(f"{filename}: {sum(1 for c in all_chunks if c['source'] == source)} chunks")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(all_chunks)} chunks total to {OUTPUT_PATH}")


if __name__ == "__main__":
    build_chunks()

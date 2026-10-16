import os
import json
import pdfplumber
import subprocess
import tempfile

TESSERACT_PATH = r"C:\Users\University\AppData\Local\Tesseract-OCR\tesseract.exe"
PDF_DIR = "data/pdfs"
OUTPUT_DIR = "data/extracted"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_pdf(filepath):
    pages_data = []
    with pdfplumber.open(filepath) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if not text or len(text.strip()) < 50:
                ocr_text = ocr_page(page)
                if ocr_text and len(ocr_text.strip()) > len((text or "").strip()):
                    text = ocr_text
            if text:
                pages_data.append({
                    "page": i + 1,
                    "text": text
                })
    return pages_data

def ocr_page(page):
    """Render a page as an image and run Tesseract OCR on it directly."""
    image = page.to_image(resolution=300).original
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "page.png")
        image.save(img_path)
        out_base = os.path.join(tmpdir, "page_ocr")
        subprocess.run([TESSERACT_PATH, img_path, out_base], check=True, capture_output=True)
        with open(out_base + ".txt", "r", encoding="utf-8") as f:
            return f.read()

def main():
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]
    print(f"Found {len(pdf_files)} PDF files")

    for filename in pdf_files:
        filepath = os.path.join(PDF_DIR, filename)
        print(f"Extracting: {filename}")
        pages_data = extract_pdf(filepath)

        output_filename = filename.replace(".pdf", ".json")
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"source": filename, "pages": pages_data}, f, ensure_ascii=False, indent=2)

        print(f"  -> saved {len(pages_data)} pages to {output_path}")

if __name__ == "__main__":
    main()
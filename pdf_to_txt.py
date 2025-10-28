import os
import json
from typing import Optional
import PyPDF2  # or: from pypdf import PdfReader as PdfReader

def convert_pdfs_to_txt(
    pdf_folder: str = "downloaded_pdfs",
    output_folder: str = "txt_output",
    url_map_path: Optional[str] = None
):
    os.makedirs(output_folder, exist_ok=True)

    # Optional: load a filename->URL mapping if you saved it during download
    url_map = {}
    if url_map_path and os.path.exists(url_map_path):
        try:
            with open(url_map_path, "r", encoding="utf-8") as f:
                url_map = json.load(f)
        except Exception as e:
            print(f"Warning: couldn't read URL map ({url_map_path}): {e}")

    for filename in os.listdir(pdf_folder):
        if not filename.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(pdf_folder, filename)
        txt_filename = os.path.splitext(filename)[0] + ".txt"
        txt_path = os.path.join(output_folder, txt_filename)

        try:
            with open(pdf_path, "rb") as pdf_file:
                reader = PyPDF2.PdfReader(pdf_file)

                # Try to handle simple encryption (owner-locked but no password)
                if getattr(reader, "is_encrypted", False):
                    try:
                        reader.decrypt("")  # empty password sometimes works
                    except Exception:
                        pass  # leave as-is; extraction may still fail

                # Read metadata & extract text WHILE FILE IS OPEN
                metadata = getattr(reader, "metadata", None)
                source_url = None

                # Prefer the explicit mapping (if provided)
                if url_map:
                    # Try exact filename first, then a fallback without case sensitivity
                    source_url = url_map.get(filename)
                    if not source_url:
                        source_url = url_map.get(filename.strip())
                # Fall back to embedded metadata key if present
                if not source_url and metadata and "/SourceURL" in metadata:
                    source_url = metadata["/SourceURL"]

                # Extract text
                chunks = []
                for i, page in enumerate(reader.pages):
                    try:
                        txt = page.extract_text() or ""
                    except Exception as page_err:
                        print(f"  Page {i+1} of {filename}: {page_err}")
                        txt = ""
                    chunks.append(txt)

                text_content = "\n\n".join(chunks)

            # Now the file is closed; write the TXT
            with open(txt_path, "w", encoding="utf-8", errors="ignore") as out:
                out.write(f"Source URL: {source_url or 'UNKNOWN'}\n\n")
                out.write(text_content)

            print(f"Converted: {filename} → {txt_filename}")

        except Exception as e:
            print(f"Error converting {filename}: {e}")

if __name__ == "__main__":
    # If you have a mapping JSON created during download, pass its path below
    convert_pdfs_to_txt(pdf_folder="downloaded_pdfs", output_folder="txt_output", url_map_path="sources.json")

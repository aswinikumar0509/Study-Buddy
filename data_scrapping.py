import os
import requests
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup

def download_pdfs_from_page(page_url, download_folder="downloaded_pdfs"):
    # Create the download folder if it doesn't exist
    os.makedirs(download_folder, exist_ok=True)

    # Fetch page content
    response = requests.get(page_url)
    response.raise_for_status()
    soup = BeautifulSoup(response.content, "html.parser")

    # Find all links ending in .pdf
    pdf_links = set()
    for link in soup.find_all("a", href=True):
        href = link['href']
        if href.lower().endswith(".pdf"):
            full_url = urljoin(page_url, href)
            pdf_links.add(full_url)

    # Download each PDF found
    for pdf_url in pdf_links:
        try:
            print(f"Downloading: {pdf_url}")
            r = requests.get(pdf_url, stream=True)
            r.raise_for_status()

            # Determine filename
            parsed = urlparse(pdf_url)
            filename = os.path.basename(parsed.path)
            safe_filename = filename or "downloaded_file.pdf"
            filepath = os.path.join(download_folder, safe_filename)

            # Avoid overwriting; add a counter if needed
            if os.path.exists(filepath):
                base, ext = os.path.splitext(safe_filename)
                counter = 1
                while os.path.exists(os.path.join(download_folder, f"{base}_{counter}{ext}")):
                    counter += 1
                filepath = os.path.join(download_folder, f"{base}_{counter}{ext}")

            # Save the file
            with open(filepath, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

            print(f"Saved to: {filepath}")
        except Exception as e:
            print(f"Error downloading {pdf_url}: {e}")

if __name__ == "__main__":
    target_url = "https://www.drishtiias.com/free-downloads/ncert-history-downloads"
    download_pdfs_from_page(target_url)

import os
from pathlib import Path
from typing import List, Union

from src.common.logger import get_logger
from src.common.custom_exception import CustomException
from langchain_community.document_loaders import TextLoader
from langchain.schema import Document

logger = get_logger(__name__)

# ---------------------- Single-file loader ----------------------
def load_documents_from_text_file(file_path: Union[str, Path], encoding: str = "utf-8") -> List[Document]:
    """
    Load a single .txt file with LangChain's TextLoader.
    Accepts str or Path; validates that the path is an existing file.
    """
    try:
        p = Path(file_path)
        if p.is_dir():
            raise IsADirectoryError(
                f"Got a directory, expected a file: {p}. "
                "Use load_documents_from_directory() for folders."
            )
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"File does not exist: {p}")

        loader = TextLoader(str(p), encoding=encoding)
        docs = loader.load()
        logger.info(f"Loaded {len(docs)} documents from {p}")
        return docs

    except Exception as e:
        logger.error(f"Error loading documents from {file_path}: {e}")
        return []

# ---------------------- Minimal metadata ----------------------
def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """
    Filters Document objects to include only minimal metadata: 'source'.
    """
    minimal_docs: List[Document] = []
    try:
        for doc in docs:
            meta = doc.metadata or {}
            source = meta.get("source", "unknown")
            minimal_docs.append(
                Document(page_content=doc.page_content, metadata={"source": source})
            )
        logger.info(f"Filtered to {len(minimal_docs)} minimal documents.")
    except Exception as e:
        logger.error(f"Error filtering documents: {e}")

    return minimal_docs

# ---------------------- Directory loader (loads ALL .txt files) ----------------------
def load_documents_from_directory(
    directory: Union[str, Path],
    encoding: str = "utf-8",
    recursive: bool = True,
) -> List[Document]:
    """
    Loads all text files from a directory and returns them as a list of Document objects.
    - recursive=True searches **/*.txt (case-insensitive)
    - recursive=False searches *.txt (top level only)
    """
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise CustomException(f"Directory {dir_path} does not exist or is not a directory.")

    # Case-insensitive .txt pattern
    pattern = "**/*.[tT][xX][tT]" if recursive else "*.[tT][xX][tT]"

    files = sorted(dir_path.rglob(pattern) if recursive else dir_path.glob(pattern))
    if not files:
        logger.warning(f"No .txt files found in {dir_path} (recursive={recursive}). Pattern: {pattern}")
        return []

    all_docs: List[Document] = []
    for f in files:
        all_docs.extend(load_documents_from_text_file(f, encoding=encoding))

    if not all_docs:
        logger.warning(f"No documents could be loaded from {dir_path}.")
        return []

    return filter_to_minimal_docs(all_docs)

# ---------------------- NEW: Smart loader (file / directory / glob) ----------------------
def load_documents(
    path_or_pattern: Union[str, Path],
    encoding: str = "utf-8",
    recursive: bool = True,
) -> List[Document]:
    """
    Smart entry point:
    - If a file path -> loads that single file
    - If a directory -> loads all .txt files within (recursive by default)
    - If a glob pattern (*, ?, [) -> expands and loads all matched .txt files
    Returns minimal-metadata Documents.
    """
    p = Path(path_or_pattern)

    # 1) File
    if p.exists() and p.is_file():
        docs = load_documents_from_text_file(p, encoding=encoding)
        return filter_to_minimal_docs(docs)

    # 2) Directory
    if p.exists() and p.is_dir():
        return load_documents_from_directory(p, encoding=encoding, recursive=recursive)

    # 3) Glob pattern (e.g., "C:/.../txt_output/*.txt")
    s = str(path_or_pattern)
    if any(ch in s for ch in ["*", "?", "["]):
        matched_files = sorted(Path().glob(s))
        txt_files = [f for f in matched_files if f.is_file() and f.suffix.lower() == ".txt"]
        if not txt_files:
            logger.warning(f"Glob matched no .txt files: {s}")
            return []
        all_docs: List[Document] = []
        for f in txt_files:
            all_docs.extend(load_documents_from_text_file(f, encoding=encoding))
        return filter_to_minimal_docs(all_docs)

    # 4) Not found
    msg = f"Path does not exist and is not a glob: {p}"
    logger.error(msg)
    raise FileNotFoundError(msg)


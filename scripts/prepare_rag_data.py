"""
Utility script to prepare RAG data from local files.

This script:
- Extracts text from PDFs in `rag_docs/raw/`
- Processes text files from `rag_docs/raw/`
- Chunks documents appropriately (especially case summaries)
- Writes chunked documents to `rag_docs/processed/`
- Builds/updates the ChromaDB collection for retrieval

Usage (from project root, with venv activated):

    python -m scripts.prepare_rag_data
"""

from __future__ import annotations

from pathlib import Path

from app.config import RAG_DOCS_RAW_DIR, RAG_DOCS_PROCESSED_DIR
from app.rag import build_chroma_collection


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text from a PDF file."""
    try:
        from pypdf import PdfReader
        
        reader = PdfReader(pdf_path)
        text_parts = []
        for page in reader.pages:
            text_parts.append(page.extract_text())
        return "\n".join(text_parts)
    except ImportError:
        print(f"WARNING: pypdf not installed. Cannot extract text from {pdf_path.name}")
        return ""
    except Exception as e:
        print(f"ERROR: Failed to extract text from {pdf_path.name}: {e}")
        return ""


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """
    Split text into chunks with overlap.
    
    For case summaries (fraud_cases.txt), split by double newlines (each case is separate).
    For other documents, split by character count.
    """
    # If text contains double newlines, treat each paragraph as a chunk (for case summaries)
    if "\n\n" in text:
        chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
        # Filter out very short chunks
        chunks = [chunk for chunk in chunks if len(chunk) > 50]
        return chunks
    
    # Otherwise, chunk by character count with overlap
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end - overlap
        if start >= len(text):
            break
    
    return chunks


def process_pdf(pdf_path: Path) -> None:
    """Extract text from PDF and save as chunked text file."""
    print(f"Processing PDF: {pdf_path.name}...")
    text = extract_text_from_pdf(pdf_path)
    
    if not text:
        print(f"  Skipping {pdf_path.name} (no text extracted)")
        return
    
    # Clean up text
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove excessive whitespace
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    text = "\n".join(lines)
    
    # Chunk the document
    chunks = chunk_text(text, chunk_size=1000, overlap=200)
    
    # Save as text file (one chunk per line, separated by double newline)
    output_path = RAG_DOCS_PROCESSED_DIR / f"{pdf_path.stem}.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(chunks))
    
    print(f"  Extracted {len(chunks)} chunks from {pdf_path.name}")


def process_text_file(txt_path: Path) -> None:
    """Process a text file, chunking if needed."""
    print(f"Processing text file: {txt_path.name}...")
    text = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
    
    if not text:
        print(f"  Skipping {txt_path.name} (empty file)")
        return
    
    # For fraud_cases.txt, each case is already separated by double newline
    # Just copy it as-is (will be chunked by double newline in chunk_text)
    if txt_path.stem == "fraud_cases":
        # Count cases
        cases = [case.strip() for case in text.split("\n\n") if case.strip()]
        output_path = RAG_DOCS_PROCESSED_DIR / txt_path.name
        output_path.write_text(text, encoding="utf-8")
        print(f"  Processed {len(cases)} cases from {txt_path.name}")
    else:
        # For other text files, chunk if they're long
        if len(text) > 2000:
            chunks = chunk_text(text, chunk_size=1000, overlap=200)
            output_path = RAG_DOCS_PROCESSED_DIR / txt_path.name
            with open(output_path, "w", encoding="utf-8") as f:
                f.write("\n\n".join(chunks))
            print(f"  Chunked into {len(chunks)} pieces")
        else:
            # Small files, just copy
            output_path = RAG_DOCS_PROCESSED_DIR / txt_path.name
            output_path.write_text(text, encoding="utf-8")
            print(f"  Copied as single document")


def prepare_rag_documents() -> None:
    """Process all documents in rag_docs/raw/ and prepare for RAG."""
    RAG_DOCS_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    if not RAG_DOCS_RAW_DIR.exists():
        print(f"WARNING: {RAG_DOCS_RAW_DIR} does not exist. Creating it...")
        RAG_DOCS_RAW_DIR.mkdir(parents=True, exist_ok=True)
        return
    
    # Process PDFs
    pdf_files = list(RAG_DOCS_RAW_DIR.glob("*.pdf"))
    if pdf_files:
        print(f"\nFound {len(pdf_files)} PDF file(s):")
        for pdf_path in pdf_files:
            process_pdf(pdf_path)
    
    # Process text files
    txt_files = list(RAG_DOCS_RAW_DIR.glob("*.txt"))
    if txt_files:
        print(f"\nFound {len(txt_files)} text file(s):")
        for txt_path in txt_files:
            process_text_file(txt_path)
    
    # Also process files already in processed/ (like fraud_cases.txt from generate_synthetic_cases)
    processed_txt_files = list(RAG_DOCS_PROCESSED_DIR.glob("*.txt"))
    if processed_txt_files:
        print(f"\nFound {len(processed_txt_files)} file(s) already in processed/:")
        for txt_path in processed_txt_files:
            if txt_path.stem == "fraud_cases":
                # Already processed by generate_synthetic_cases, just verify
                text = txt_path.read_text(encoding="utf-8", errors="ignore")
                cases = [case.strip() for case in text.split("\n\n") if case.strip()]
                print(f"  {txt_path.name}: {len(cases)} cases ready")


def main() -> None:
    print("=" * 60)
    print("Preparing RAG Documents")
    print("=" * 60)
    
    prepare_rag_documents()
    
    print("\n" + "=" * 60)
    print("Building/updating ChromaDB collection...")
    print("=" * 60)
    build_chroma_collection()
    print("\nChromaDB collection ready!")
    print(f"Collection location: {RAG_DOCS_PROCESSED_DIR / 'chroma_db'}")


if __name__ == "__main__":
    main()


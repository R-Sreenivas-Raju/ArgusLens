# ingest.py
import os
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def _load_csv_row_by_row(file_path):
    """
    Loads a CSV file where each row is treated as a separate document.
    """
    df = pd.read_csv(file_path)
    docs = []
    for index, row in df.iterrows():
        # Combine all columns into a single string for the page_content
        content = ". ".join(f"{col.strip()}: {str(val).strip()}" for col, val in row.items())
        
        # The metadata will contain the source and row number for context
        doc = Document(
            page_content=content,
            metadata={"source": file_path, "row": index}
        )
        docs.append(doc)
    print(f"  [+] Loaded {len(docs)} documents from CSV: {file_path}")
    return docs

def load_and_chunk(file_path):
    """
    Loads a document and splits it into chunks.
    Handles PDF, TXT, and CSV files.
    For CSVs, each row becomes a document and is not split further.
    """
    file_extension = os.path.splitext(file_path)[1].lower()
    
    # Step 1: Load the file based on its extension
    if file_extension == ".pdf":
        loader = PyPDFLoader(file_path)
        documents = loader.load()
    elif file_extension == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()
    elif file_extension == ".csv":
        # For CSVs, we use our custom row-by-row loader and return chunks directly
        chunks = _load_csv_row_by_row(file_path)
        print(f"  [+] CSV processed into {len(chunks)} separate documents (chunks).")
        return chunks
    else:
        raise ValueError(f"Unsupported file type: {file_extension}. Use PDF, TXT, or CSV.")

    print(f"  [+] Loaded {len(documents)} document(s) from: {file_path}")

    # Step 2: Split the loaded documents into smaller chunks (for PDF/TXT)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    print(f"  [+] Split into {len(chunks)} chunks.")
    
    return chunks

# 🔽 This part runs only if you run this file directly for testing
if __name__ == "__main__":
    all_chunks = []
    data_dir = "data"
    for filename in os.listdir(data_dir):
        file_path = os.path.join(data_dir, filename)
        if os.path.isfile(file_path):
            try:
                chunks = load_and_chunk(file_path)
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"  [SKIP] Error processing {filename}: {e}")

    print(f"\n  [DONE] Ingestion complete. Total chunks: {len(all_chunks)}")
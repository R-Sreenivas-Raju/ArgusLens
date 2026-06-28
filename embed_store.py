# embed_store.py
# Builds and saves the FAISS vector store from all files in the /data directory.
# Run this script once before launching the app, or whenever documents change.
# Usage: python embed_store.py

from pathlib import Path
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from ingest import load_and_chunk


def build_vector_store(data_dir: str = "data", output_dir: str = "vector_store"):
    """
    Loads all documents from data_dir, chunks them, embeds using
    BAAI/bge-base-en-v1.5, and saves a FAISS index to output_dir.
    """
    print("ArgusLens -- Vector Store Builder")
    print("   Embedding model : BAAI/bge-base-en-v1.5")
    print(f"  Source directory: {data_dir}/")
    print(f"  Output directory: {output_dir}/\n")

    # Load embedding model
    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    all_chunks = []

    # Ingest all files in data directory
    for file in Path(data_dir).rglob("*.*"):
        print(f"  [+] Ingesting: {file.name}")
        try:
            chunks = load_and_chunk(str(file))
            print(f"      OK  {len(chunks)} chunks extracted")
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"      SKIP {file.name}: {e}")

    if not all_chunks:
        print("\nERROR: No chunks found. Check your data directory.")
        return

    print(f"\n  Total chunks: {len(all_chunks)}")
    print("  Building FAISS index...")

    db = FAISS.from_documents(all_chunks, embedding_model)
    db.save_local(output_dir)

    print(f"  Done. Vector store saved to '{output_dir}/'")
    print("  Launch the app with: streamlit run app.py")


if __name__ == "__main__":
    build_vector_store()

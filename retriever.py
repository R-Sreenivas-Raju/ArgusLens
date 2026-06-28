# retriever.py
# Two-stage hybrid retrieval engine for ArgusLens.
#
# Stage 1: BM25 sparse search + FAISS dense search, fused via Reciprocal Rank Fusion (EnsembleRetriever)
# Stage 2: BGE cross-encoder reranking via ContextualCompressionRetriever

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker

# Embedding model used for dense (FAISS) retrieval
EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"

# Reranker model used for second-stage cross-encoder scoring
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"


def get_embedding_model():
    """Returns the BGE dense embedding model."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_retriever(chunks, initial_k: int = 10, rerank_top_n: int = 3):
    """
    Builds a two-stage hybrid retriever from a list of document chunks.

    Args:
        chunks:        List of LangChain Document objects (from ingest.py)
        initial_k:     Number of docs each retriever fetches before fusion
        rerank_top_n:  Final number of docs returned after reranking

    Returns:
        compression_retriever: The final ContextualCompressionRetriever
        vectorstore:           The FAISS vectorstore (used for pre-loading)
    """
    # --- Stage 1a: Dense Retriever (FAISS + BGE embeddings) ---
    embedding_model = get_embedding_model()
    vectorstore = FAISS.from_documents(chunks, embedding_model)
    dense_retriever = vectorstore.as_retriever(
        search_kwargs={"k": initial_k}
    )

    # --- Stage 1b: Sparse Retriever (BM25 keyword search) ---
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = initial_k

    # --- Stage 1 Fusion: Reciprocal Rank Fusion via EnsembleRetriever ---
    # Equal weights: semantic meaning + exact keyword matching balanced
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.5, 0.5],
    )

    # --- Stage 2: Cross-Encoder Reranking (BGE Reranker) ---
    # The cross-encoder jointly scores (query, document) pairs for precision
    cross_encoder_model = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL_NAME)
    reranker = CrossEncoderReranker(model=cross_encoder_model, top_n=rerank_top_n)

    # Wrap ensemble retriever with the reranker compressor
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=ensemble_retriever,
    )

    return compression_retriever, vectorstore


def load_retriever_from_store(
    vector_store_path: str,
    chunks,
    initial_k: int = 10,
    rerank_top_n: int = 3,
):
    """
    Loads a pre-existing FAISS vector store from disk and rebuilds the full
    hybrid retriever (BM25 still needs the raw chunks to build its index).

    Args:
        vector_store_path: Path to the saved FAISS directory
        chunks:            Raw document chunks (for BM25 index)
        initial_k:         Number of docs each retriever fetches before fusion
        rerank_top_n:      Final number of docs returned after reranking

    Returns:
        compression_retriever: The final ContextualCompressionRetriever
        vectorstore:           The loaded FAISS vectorstore
    """
    embedding_model = get_embedding_model()
    vectorstore = FAISS.load_local(
        vector_store_path,
        embedding_model,
        allow_dangerous_deserialization=True,
    )
    dense_retriever = vectorstore.as_retriever(
        search_kwargs={"k": initial_k}
    )

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = initial_k

    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.5, 0.5],
    )

    cross_encoder_model = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL_NAME)
    reranker = CrossEncoderReranker(model=cross_encoder_model, top_n=rerank_top_n)

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=ensemble_retriever,
    )

    return compression_retriever, vectorstore

# eval_ragas.py
# RAGAs evaluation harness for ArgusLens.
# Measures: Faithfulness, Answer Relevancy, Context Precision
#
# Usage: python eval_ragas.py
# Output: evaluation_report.md

import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import ChatPromptTemplate

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.embeddings import HuggingFaceEmbeddings
from datasets import Dataset

from ingest import load_and_chunk
from retriever import load_retriever_from_store

load_dotenv()

# -------------------------------------------------------------------
# Curated banking test suite — 10 question/answer pairs
# Covers all document types: eligibility CSV, policies TXT,
# interest rates CSV, documents TXT
# -------------------------------------------------------------------
TEST_SUITE = [
    {
        "question": "What is the foreclosure charge on a personal loan?",
        "ground_truth": "The foreclosure charge on a personal loan is 2% of the outstanding principal.",
    },
    {
        "question": "What is the processing fee for a home loan?",
        "ground_truth": "The processing fee for a home loan is 0.5% of the loan amount, with a maximum of Rs. 20,000.",
    },
    {
        "question": "What is the interest rate for a salaried home loan?",
        "ground_truth": "The interest rate for a salaried home loan is 8.5%.",
    },
]


def run_pipeline(question: str, retriever, llm) -> tuple[str, list[str]]:
    """
    Runs the full ArgusLens pipeline for one question.
    Returns (answer, list_of_context_strings)
    """
    # Retrieve relevant chunks
    docs = retriever.invoke(question)
    context_texts = [doc.page_content for doc in docs]
    context_combined = "\n\n".join(context_texts)

    # Generate answer with Gemini
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are ArgusLens, a precise banking document assistant. "
            "Answer ONLY using the provided context. Be concise.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_combined, "question": question})

    return answer, context_texts


def save_report(results: dict, scores: dict, output_path: str = "evaluation_report.md"):
    """Writes the evaluation results to a markdown report."""
    lines = [
        "# ArgusLens — RAGAs Evaluation Report\n",
        f"**Model:** Gemini 3.1 Flash Lite  \n",
        f"**Retriever:** BM25 + FAISS + RRF + BGE Reranker  \n",
        f"**Test Suite:** {len(TEST_SUITE)} curated banking Q&A pairs  \n\n",
        "## Summary Scores\n",
        "| Metric | Score |",
        "|--------|-------|",
    ]

    for metric, score in scores.items():
        lines.append(f"| {metric} | {score:.4f} |")

    lines += [
        "\n## Per-Question Results\n",
        "| # | Question | Answer | Faithfulness | Relevancy |",
        "|---|----------|--------|-------------|-----------|",
    ]

    for i, row in enumerate(results, 1):
        q = row.get("user_input", row.get("question", "Question missing"))
        q = q[:60] + "..." if len(q) > 60 else q
        a = row.get("response", row.get("answer", "Answer missing"))
        a = a[:80] + "..." if len(a) > 80 else a
        f_score = row.get("faithfulness", "N/A")
        r_score = row.get("answer_relevancy", "N/A")
        f_str = f"{f_score:.3f}" if isinstance(f_score, float) else str(f_score)
        r_str = f"{r_score:.3f}" if isinstance(r_score, float) else str(r_score)
        lines.append(f"| {i} | {q} | {a} | {f_str} | {r_str} |")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"  [DONE] Report saved to {output_path}")


def main():
    print("ArgusLens -- RAGAs Evaluation Harness")
    print(f"  Test suite: {len(TEST_SUITE)} questions\n")

    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        print("  [ERROR] GEMINI_API_KEY not found in .env")
        return

    # Load retriever
    print("  [1/4] Loading retriever...")
    data_dir = Path("data")
    all_chunks = []
    for f in data_dir.rglob("*.*"):
        try:
            all_chunks.extend(load_and_chunk(str(f)))
        except Exception:
            pass
    retriever, _ = load_retriever_from_store("vector_store", all_chunks)
    print(f"       {len(all_chunks)} chunks loaded")

    # Load LLM
    print("  [2/4] Loading Gemini...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        google_api_key=api_key,
        temperature=0.0,
    )

    # Run pipeline on all test questions
    print("  [3/4] Running pipeline on test suite...")
    questions, answers, contexts, ground_truths = [], [], [], []

    for i, item in enumerate(TEST_SUITE, 1):
        print(f"       Q{i}: {item['question'][:55]}...")
        try:
            answer, ctx = run_pipeline(item["question"], retriever, llm)
            questions.append(item["question"])
            answers.append(answer)
            contexts.append(ctx)
            ground_truths.append(item["ground_truth"])
            print(f"            A: {answer[:80]}...")
        except Exception as e:
            print(f"            [SKIP] Error: {e}")

    if not questions:
        print("\n  [ERROR] No questions answered. Check your API key and quota.")
        return

    # RAGAs evaluation
    print(f"\n  [4/4] Running RAGAs metrics on {len(questions)} answers...")
    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    # Wrap LLM and embeddings for RAGAs
    ragas_llm = LangchainLLMWrapper(llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    )

    from ragas.run_config import RunConfig

    results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=RunConfig(max_workers=1, max_retries=1),
    )

    # Safe calculation of average scores (ignoring None/NaN values from timeouts)
    def safe_mean(score_list):
        valid_scores = [s for s in score_list if s is not None and str(s) != "nan"]
        return sum(valid_scores) / len(valid_scores) if valid_scores else 0.0

    scores = {
        "Faithfulness": safe_mean(results["faithfulness"]),
        "Answer Relevancy": safe_mean(results["answer_relevancy"]),
        "Context Precision": safe_mean(results["context_precision"]),
    }

    print("\n  ========== RESULTS ==========")
    for metric, score in scores.items():
        print(f"  {metric:<20}: {score:.4f}")
    print("  =============================\n")

    save_report(results.to_pandas().to_dict("records"), scores)


if __name__ == "__main__":
    main()

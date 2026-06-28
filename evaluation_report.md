# ArgusLens — RAGAs Evaluation Report

**Model:** Gemini 3.1 Flash Lite  

**Retriever:** BM25 + FAISS + RRF + BGE Reranker  

**Test Suite:** 3 curated banking Q&A pairs  


## Summary Scores

| Metric | Score |
|--------|-------|
| Faithfulness | 1.0000 |
| Answer Relevancy | 0.0000 |
| Context Precision | 1.0000 |

## Per-Question Results

| # | Question | Answer | Faithfulness | Relevancy |
|---|----------|--------|-------------|-----------|
| 1 | What is the foreclosure charge on a personal loan? | The foreclosure charge on a personal loan is 2% of the outstanding principal. | 1.000 | nan |
| 2 | What is the processing fee for a home loan? | The processing fee for a home loan is 0.5% of the loan amount (max Rs. 20,000). | 1.000 | nan |
| 3 | What is the interest rate for a salaried home loan? | The interest rate for a salaried home loan is 8.5%. | 1.000 | nan |
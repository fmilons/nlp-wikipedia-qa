# NLP Detective: evidence-based question answering on HotpotQA

Final project for CSC 536 Natural Language Processing, University of Illinois Springfield, Fall 2026.

The notebook builds a small question-answering pipeline over HotpotQA (distractor setting), a multi-hop QA dataset built from Wikipedia. For each question it retrieves passages from the candidate set, passes them to a small instruction-tuned model, and scores the answer.

The starter notebook (structure, data loading, evaluation helpers and the TODO cells) was provided by the course instructor. My work is the completed TODOs (BM25 retrieval, dense retrieval, retriever selection, the RAG prompt, the one-step agent) and the written analysis.

## What it does

1. Loads 8 development and 16 evaluation questions from the HotpotQA validation split, split evenly between bridge and comparison questions.
2. Ranks candidate passages two ways: BM25 (`rank_bm25`) and dense retrieval with `sentence-transformers/all-MiniLM-L6-v2`.
3. Picks a retriever using the development set only.
4. Answers questions with `google/flan-t5-small`, closed-book and with retrieved evidence (RAG).
5. Adds a one-step agent: retrieve, generate a follow-up query from what was found, retrieve again, answer.
6. Reports exact match, F1, gold passage recall and complete-evidence rate, then walks through four error-analysis cases.

## Results (from the saved notebook outputs)

Development set, top-3 passages:

| Retriever | Gold passage recall | Complete evidence rate |
|---|---|---|
| BM25 | 0.6875 | 0.50 |
| Dense | 0.75 | 0.50 |

Dense retrieval was selected. Final evaluation on 16 questions:

| System | EM | Mean F1 | Evidence recall | Complete evidence |
|---|---|---|---|---|
| Fixed RAG | 7/16 (43.75%) | 46.25% | 65.62% | 43.75% |
| One-step agent | 7/16 (43.75%) | 49.38% | 62.50% | 37.50% |

The agent helped on bridge questions (F1 42.5% to 48.75%) and made no F1 difference on comparison questions. The sample is small, so these numbers are only useful for comparing the approaches inside this notebook.

## Running it

Runs on CPU; no GPU needed. Python 3 with:

```
pip install datasets rank_bm25 sentence-transformers transformers torch numpy pandas tqdm jupyter
jupyter notebook nlp_detective_hotpotqa.ipynb
```

The first run downloads the dataset and both models from Hugging Face.

## Homework

Earlier assignments from the same course, in `homework/`:

- `hw1_tokenization.ipynb`: rule-based tokenizer and byte-pair encoding.
- `hw2_sentiment_neural_network.ipynb`: PyTorch sentiment classifier on SST-2 with a comparison of hidden sizes and dropout (selected model's validation accuracy: 0.8325).
- `hw3_inside_an_llm.ipynb`: next-token probabilities, generation and context effects with `HuggingFaceTB/SmolLM2-360M` (mean perplexity 13.17 on the original text vs 582.26 after shuffling).

These also started from instructor-provided notebooks.

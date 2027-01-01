# Example Interaction Log

This file records example outputs from the document Q&A tools using a sample corpus
of five NLP research papers. The examples illustrate single-document retrieval,
grounded responses when context is insufficient, multi-document synthesis, and
document listing.

The answers below are representative outputs from `qa_tool.QATool.answer()`,
the same function called by the MCP `query_documents` tool.

## Sample corpus

| File | Title |
|---|---|
| `C18-1117.pdf` | *Diachronic word embeddings and semantic shifts: a survey* |
| `D19-1539.pdf` | *Cloze-driven Pretraining of Self-attention Networks* |
| `P19-1164.pdf` | *Evaluating Gender Bias in Machine Translation* |
| `P19-1598.pdf` | *Barack's Wife Hillary: Using Knowledge Graphs for Fact-Aware Language Modeling* |
| `W18-4401.pdf` | *Benchmarking Aggression Identification in Social Media* |

---

## Interaction 1 – Single-document factual question

**Tool:** `query_documents`

**Input:**
```json
{
  "question": "What method does the Cloze-driven Pretraining paper propose, and how does it differ from BERT-style masked language modeling?",
  "top_k": 6
}
```

**Output:**
```text
The Cloze-driven Pretraining paper proposes a bi-directional transformer
architecture that uses a cloze-style training objective. This model predicts
every token in the training data by having to predict the center word given
left-to-right and right-to-left context representations, solving a cloze-style
word reconstruction task where each word is ablated and must be predicted given
the rest of the text.
This method differs from BERT-style masked language modeling in the following
ways:
*   BERT tailors pretraining to capture dependencies between sentences via a
    next sentence prediction task and by constructing training examples of
    sentence-pairs with input markers. In contrast, the proposed model does not
    adapt training examples to resemble end-task data and does not solve a
    denoising task during training.
*   BERT considers only a single data source (BooksCorpus or BooksCorpus and
    Wikipedia data) for pretraining, whereas this study ablates the effect of
    various amounts of training data and different data sources.
Sources: [2], [3], [4], [5]

---
**Sources:**
- D19-1539.pdf – page 1
- D19-1539.pdf – page 2
```

---

## Interaction 2 – Grounded response when context is insufficient

**Tool:** `query_documents`

**Input:**
```json
{
  "question": "What evaluation metrics are used in the aggression identification shared task, and how were participating systems ranked?",
  "top_k": 6
}
```

**Output:**
```text
Participating systems were ranked and evaluated based on the best of their
three runs [5].

The provided context does not specify the exact evaluation metrics used in
the aggression identification shared task.

---
**Sources:**
- W18-4401.pdf – page 3
- W18-4401.pdf – page 8
- W18-4401.pdf – page 2
```

---

## Interaction 3 – Multi-document synthesis

**Tool:** `query_documents`

**Input:**
```json
{
  "question": "Across the indexed papers, how is the role of pretraining or contextual embeddings discussed? Pull together what the cloze-pretraining paper and the diachronic word embeddings survey each say about why representation learning matters.",
  "top_k": 6
}
```

**Output:**
```text
The cloze-pretraining paper (D19-1539.pdf) discusses pretraining as a method
that provides significant performance gains for language understanding
problems. It highlights that using multiple sentences per training example is
crucial, pre-training performance improves with more data (up to 18B tokens
and likely beyond), and a novel cloze-driven training regime is more effective
than separate left and right token prediction. Language model pretraining has
been shown to improve language understanding (D19-1539.pdf, page 1, 2).
The diachronic word embeddings survey (C18-1117.pdf) discusses "temporal
embeddings," "diachronic embeddings," and "dynamic embeddings" as important
forms of representation learning for analyzing semantic change over time. This
approach is valuable for finding different words with similar meanings at
various points in time and for mining texts for cultural semantic shifts that
indicate real-world events. It is considered a good use case of deep learning
for computational linguistics research, with applications in historical
linguistics, sociolinguistics, and digital humanities (C18-1117.pdf, page 1, 9).
**Sources:**
*   D19-1539.pdf – page 1, 2
*   C18-1117.pdf – page 1, 9

---
**Sources:**
- D19-1539.pdf – page 2
- C18-1117.pdf – page 1
- D19-1539.pdf – page 9
- D19-1539.pdf – page 1
- C18-1117.pdf – page 9
- C18-1117.pdf – page 13
```

The deduplicated `Sources:` block at the bottom is the canonical source list
returned by the server — it lists every chunk that contributed to the answer,
drawn from two different documents.

---

## Interaction 4 – `list_documents` tool

**Tool:** `list_documents`

**Input:**
```json
{}
```

**Output:**
```text
**Ingested documents:**
- C18-1117.pdf
- D19-1539.pdf
- P19-1164.pdf
- P19-1598.pdf
- W18-4401.pdf
```

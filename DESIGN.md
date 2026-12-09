# HyDE RAG Design: Healthcare Document Q&A

Part A is the six-step indexing pipeline (offline, runs on upload). Part B is the HyDE query flow (online, runs per question). Prompt sections refer to system_prompt.md.

## Part A. Indexing pipeline

```
PDF/DOCX/TXT ─► [1 Data format] ─► [2 Chunking] ─► [3 Tokenization]
                                                         │
                       [6 Vector store] ◄─ [5 Indexing] ◄─ [4 Embeddings]
```

### 1. Data format
- **Input:** PDF (primary), plus DOCX, TXT and Markdown if needed.
- **Process:** extract text per page (pypdf for text PDFs). Normalise to a common record: `{doc_id, doc_name, page, doc_date_or_version, text}`. Clean up whitespace, hyphenation and repeated headers and footers. Keep tables as plain text rows where possible.
- **Output:** one normalised record per page.
- **Healthcare notes:** scanned PDFs need OCR, which is out of scope at first, so reject or warn on pages with no extractable text. Optionally flag likely PHI (names, MRNs, dates of birth) here. Keep uploads in memory or encrypted storage only, and never log text.

### 2. Chunking
- **Process:** split each page's text into overlapping chunks. Start at about 800 characters with 150 overlap, preferring paragraph and sentence boundaries. Do not split mid-sentence or mid-dosage line.
- **Output:** chunks with `chunk_id`, `doc_id`, `page`, `text` and character offsets.
- **Notes:** keep section headings attached to their chunk (prepend the heading), since clinical documents depend on them (for example "Contraindications"). Tune size on real documents.

### 3. Tokenization
- **Process:** tokenize each chunk with the tokenizer that belongs to the chosen embedding model. Do not mix tokenizers.
- **Checks:** count tokens per chunk and truncate or re-split any chunk over the model's max input length. Use the same token counts to budget the context for LLM call 2.
- **Notes:** a biomedical or multilingual tokenizer handles terms like "myocardial infarction" and drug names better than a generic one.

### 4. Embeddings
- **Process:** convert each chunk to a dense vector in batches. Use the same model for chunks and for the HyDE hypotheses at query time.
- **Model choice (decided):** a local biomedical sentence-embedding model, so PHI stays on your machine. A hosted API would send text to a third party and need a HIPAA agreement.
- **Output:** a float matrix `[n_chunks, dim]`. L2-normalise it so cosine similarity equals a dot product.
- **Notes:** record the model name and version with the index. Changing the model means re-embedding everything.

### 5. Indexing
- **Process:** build a nearest-neighbour index over the vectors. At this scale an exact flat index (brute-force dot product with NumPy, or FAISS `IndexFlatIP`) is enough. Move to HNSW only if the corpus grows large.
- **Hybrid search (decided: yes):** keep a BM25 keyword index next to the vectors for exact terms like drug names and codes, and combine the two scores (for example reciprocal rank fusion). This covers the synonym and exact-match gaps either method has alone. Add the fusion weight as a tuning parameter.
- **Output:** an index that maps a query vector to the top-k `chunk_id`s with scores.

### 6. Vector store
- **Holds:** vectors, chunk text, and metadata (`doc_name`, `page`, `doc_date_or_version`, offsets), keyed by `chunk_id`, plus the embedding model name.
- **Decided: in-memory** `Store` singleton (simple, lost on restart, single user). Move to a persistent store such as Chroma, Qdrant or pgvector only if persistence becomes a requirement, with encryption at rest.
- **Operations:** `add(doc)`, `delete(doc_id)` (needed so a withdrawn document stops being retrieved), `search(vector, k)`, `get(chunk_id)`.
- **Healthcare notes:** if persisted, encrypt at rest, restrict access, and support deletion on request. Do not mix documents from different patients or tenants in one searchable store unless access is filtered by metadata.

## Part B. HyDE query flow

1. **Generate hypotheses (LLM call 1).** The question plus prompt section 6a gives 5 hypothetical answer passages with confidence scores, as JSON. If parsing fails, fall back to embedding the raw question.
2. **Embed hypotheses.** Use the same model and normalisation as step 4.
3. **Search.** Query the vector store (step 6) for the top 3 chunks per hypothesis.
4. **Score and rank.** Final confidence = 0.5 × retrieval support (mean top-k similarity divided by the maximum across hypotheses) + 0.5 × LLM confidence. Return the top 3. If the best raw similarity is below a minimum, skip the answer call and reply "The provided documents do not address this." Tune the threshold on `samples/test_queries.json`, because the right value depends on the embedding model.
5. **Grounded answer (LLM call 2).** Send the question and the best hypothesis's chunks, with prompt section 6b. The answer has Summary, Evidence with `[doc, page]` citations, Caveats, and Escalation if relevant.

## Hyperparameters

| # | Parameter | Starting value | Step | Effect and how to tune |
|---|-----------|----------------|------|------------------------|
| 1 | Chunk size / overlap | 800 / 150 characters | 2 | Larger chunks give more context but dilute matches. Smaller chunks are precise but lose context. Tune on real documents. |
| 2 | Number of hypotheses | 5 | Part B.1 | More hypotheses improve recall but cost more latency and tokens. Try 3 to 8. |
| 3 | Top-k chunks per hypothesis | 3 | Part B.3 | Higher k raises recall and adds noise to the answer context. Try 2 to 6. |
| 4 | Score blend weight (retrieval vs LLM confidence) | 0.5 / 0.5 | Part B.4 | Shifts trust between retrieval evidence and the model's self-report. Self-reported confidence is poorly calibrated, so test weighting retrieval higher. |
| 5 | Minimum similarity threshold | 0.05 (retune per embedding model) | Part B.4 | Below it the app answers "not addressed". Too low means answers from weak evidence. Too high means false refusals. |

Other knobs to keep in mind: the embedding model, the hypothesis-generation temperature, and the max context tokens for LLM call 2.

## KPIs

| # | KPI | Definition | Target (initial) |
|---|-----|------------|------------------|
| 1 | Retrieval recall@k | Share of test questions where a chunk containing the gold answer is in the retrieved top-k. | 0.85 or higher |
| 2 | Answer groundedness / citation accuracy | Share of answer claims supported by a cited chunk, checked manually or by an LLM judge. | 0.95 or higher |
| 3 | Correct refusal rate | Share of out-of-scope questions answered with "not addressed", together with a low false-refusal rate on in-scope questions. | 0.9 or higher refusals on out-of-scope, under 0.1 false refusals |
| 4 | End-to-end latency (p95) | Time from question to final answer, including both LLM calls. | Under 10 seconds |

Also track, as a safety gate, the number of PHI leaks or missed red-flag escalations on a test set. The target is zero.

Evaluate against `samples/test_queries.json`, extended with out-of-scope questions and clinical synonym cases. The targets above are starting guesses, not measured values.

## API response shape

```json
{
  "answer": "string",
  "hypotheses": [
    {
      "rank": 1,
      "hypothesis": "string",
      "confidence": 0.0,
      "retrieval_support": 0.0,
      "llm_confidence": 0.0,
      "evidence": [
        {"doc_name": "string", "page": 0, "text": "string", "similarity": 0.0}
      ]
    }
  ]
}
```

`doc_name` and `page` are additions to the shape in CLAUDE.md, so the frontend needs a matching change to show them.

## Impact on existing notes
- CLAUDE.md says retrieval is TF-IDF. With embeddings, `Store._reindex`, `Store.similarities` and the scoring in `hyde.run` change, and the TF-IDF refit-on-upload goes away (new documents are just embedded and added).
- The hypothesis JSON key is `hypothesis` (decided). system_prompt.md section 6a now matches CLAUDE.md.

## Known limits
- Confidence is a heuristic blend, not a calibrated probability.
- The similarity threshold depends on the embedding model and must be tuned.
- Scanned documents are not supported without OCR.
- Needs clinical and compliance review before any real patient data is used.

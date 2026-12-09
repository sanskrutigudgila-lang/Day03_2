"""HyDE query flow: hypotheses -> retrieve -> score -> grounded answer."""
from .config import N_HYPOTHESES, TOP_K, W_RETRIEVAL
from .llm import LLMUnavailable, chat, extract_json
from .store import store

NOT_ADDRESSED = "The provided documents do not address this."


def _hypotheses(question: str) -> tuple[list[dict], str | None]:
    prompt = (
        f"TASK: hypothesis generation (section 6a).\nQuestion: {question}\n"
        f"Write {N_HYPOTHESES} hypothetical answer passages. Return JSON only: "
        '{"hypotheses": [{"hypothesis": "...", "confidence": 0.0}]}'
    )
    try:
        data = extract_json(chat(prompt, temperature=0.7))
        items = data["hypotheses"] if isinstance(data, dict) else data
        out = [{"hypothesis": str(h["hypothesis"]),
                "llm_confidence": min(max(float(h.get("confidence", 0.5)), 0.0), 1.0)}
               for h in items][:N_HYPOTHESES]
        if out:
            return out, None
    except (LLMUnavailable, ValueError, KeyError, TypeError) as e:
        note = f"hypothesis generation failed ({e}); searched with the raw question"
    else:
        note = "no hypotheses returned; searched with the raw question"
    return [{"hypothesis": question, "llm_confidence": 0.5}], note


def run(question: str) -> dict:
    hyps, note = _hypotheses(question)
    for h in hyps:
        h["evidence"] = store.search(h["hypothesis"], TOP_K)
        sims = [e["similarity"] for e in h["evidence"]]
        h["raw_support"] = sum(sims) / len(sims) if sims else 0.0
    top = max((h["raw_support"] for h in hyps), default=0.0)
    for h in hyps:
        h["retrieval_support"] = round(h["raw_support"] / top, 4) if top > 0 else 0.0
        h["confidence"] = round(W_RETRIEVAL * h["retrieval_support"]
                                + (1 - W_RETRIEVAL) * h["llm_confidence"], 4)
    hyps.sort(key=lambda h: h["confidence"], reverse=True)
    for i, h in enumerate(hyps, 1):
        h["rank"] = i
    best_sim = max((e["similarity"] for h in hyps for e in h["evidence"]), default=0.0)

    result = {"hypotheses": hyps[:3], "notes": [note] if note else []}
    if not store.chunks or best_sim < store.min_similarity:
        result["answer"] = NOT_ADDRESSED
        return result

    context = "\n\n".join(f"[{e['doc_name']}, p. {e['page']}]\n{e['text']}"
                          for e in hyps[0]["evidence"])
    prompt = (f"TASK: grounded final answer (section 6b).\nQuestion: {question}\n\n"
              f"Retrieved passages:\n{context}")
    try:
        result["answer"] = chat(prompt)
    except LLMUnavailable as e:
        result["answer"] = f"Answer unavailable: LLM call failed ({e}). Evidence is shown below."
        result["notes"].append("answer generation failed")
    return result

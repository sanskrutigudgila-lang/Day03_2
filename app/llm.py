"""OpenRouter chat-completions client (raw httpx, no Anthropic SDK)."""
import json
import re

import httpx

from .config import OPENROUTER_API_KEY, OPENROUTER_MODEL, ROOT

URL = "https://openrouter.ai/api/v1/chat/completions"


class LLMUnavailable(Exception):
    pass


def system_prompt() -> str:
    return (ROOT / "system_prompt.md").read_text()


def chat(user: str, temperature: float = 0.2) -> str:
    if not OPENROUTER_API_KEY:
        raise LLMUnavailable("OPENROUTER_API_KEY is not set")
    try:
        r = httpx.post(
            URL,
            headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
            json={"model": OPENROUTER_MODEL, "temperature": temperature,
                  "messages": [{"role": "system", "content": system_prompt()},
                               {"role": "user", "content": user}]},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except (httpx.HTTPError, KeyError, ValueError) as e:
        raise LLMUnavailable(str(e)) from e


def extract_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    m = re.search(r"\{.*\}|\[.*\]", text, re.S)
    if not m:
        raise ValueError("no JSON found in LLM output")
    return json.loads(m.group(0))

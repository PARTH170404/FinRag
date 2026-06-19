"""
app/core/llm.py — LLM wrapper with streaming support.

Supports: openai, groq, anthropic
"""
from __future__ import annotations
from typing import Iterator
from conf.config import llm_cfg

SYSTEM_PROMPT = """You are FinRAG, an expert financial analyst assistant.
Answer questions ONLY using the provided context from financial documents.
If the context doesn't contain enough information, say so honestly.
Always cite the source document and page number when you use specific data.
Be precise with numbers, dates, and financial figures."""


def build_prompt(query: str, chunks: list[dict]) -> str:
    """Assemble context + question into a single user message."""
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        citation = f"[Source {i}: {chunk['source']}, page {chunk['page'] + 1}]"
        context_parts.append(f"{citation}\n{chunk['text']}")

    context = "\n\n---\n\n".join(context_parts)
    return f"""Context from financial documents:

{context}

---

Question: {query}

Answer based strictly on the context above. Cite sources using [Source N] notation."""


def generate(query: str, chunks: list[dict]) -> str:
    """Non-streaming generation. Returns full answer string."""
    prompt = build_prompt(query, chunks)
    provider = llm_cfg.PROVIDER

    if provider == "openai":
        return _openai(prompt)
    elif provider == "groq":
        return _groq(prompt)
    elif provider == "anthropic":
        return _anthropic(prompt)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


def generate_stream(query: str, chunks: list[dict]) -> Iterator[str]:
    """Streaming generation. Yields text tokens one at a time."""
    prompt = build_prompt(query, chunks)
    provider = llm_cfg.PROVIDER

    if provider == "openai":
        yield from _openai_stream(prompt)
    elif provider == "groq":
        yield from _groq_stream(prompt)
    elif provider == "anthropic":
        yield from _anthropic_stream(prompt)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


# ── OpenAI ────────────────────────────────────────────────────────────────────

def _openai(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=llm_cfg.OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model=llm_cfg.MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=llm_cfg.MAX_TOKENS,
    )
    return resp.choices[0].message.content


def _openai_stream(prompt: str) -> Iterator[str]:
    from openai import OpenAI
    client = OpenAI(api_key=llm_cfg.OPENAI_API_KEY)
    stream = client.chat.completions.create(
        model=llm_cfg.MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=llm_cfg.MAX_TOKENS,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


# ── Groq ──────────────────────────────────────────────────────────────────────

def _groq(prompt: str) -> str:
    from groq import Groq
    client = Groq(api_key=llm_cfg.GROQ_API_KEY)
    resp = client.chat.completions.create(
        model=llm_cfg.MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=llm_cfg.MAX_TOKENS,
    )
    return resp.choices[0].message.content


def _groq_stream(prompt: str) -> Iterator[str]:
    from groq import Groq
    client = Groq(api_key=llm_cfg.GROQ_API_KEY)
    stream = client.chat.completions.create(
        model=llm_cfg.MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=llm_cfg.MAX_TOKENS,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


# ── Anthropic ─────────────────────────────────────────────────────────────────

def _anthropic(prompt: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=llm_cfg.ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=llm_cfg.MODEL,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=llm_cfg.MAX_TOKENS,
    )
    return resp.content[0].text


def _anthropic_stream(prompt: str) -> Iterator[str]:
    import anthropic
    client = anthropic.Anthropic(api_key=llm_cfg.ANTHROPIC_API_KEY)
    with client.messages.stream(
        model=llm_cfg.MODEL,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=llm_cfg.MAX_TOKENS,
    ) as stream:
        for text in stream.text_stream:
            yield text

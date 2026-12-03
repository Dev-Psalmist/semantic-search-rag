import os


def generate_answer(question: str, contexts: list[str]) -> str:
    """Generate a grounded answer when an OpenAI-compatible API is configured."""
    if not os.getenv("OPENAI_API_KEY"):
        return (
            "No generation API key is configured. Retrieved context:\n\n"
            + "\n\n".join(contexts)
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install LLM extra: pip install -e '.[llm]'") from exc
    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )
    model = os.getenv("OPENAI_MODEL")
    if not model:
        raise ValueError("Set OPENAI_MODEL when OPENAI_API_KEY is configured")
    context = "\n\n".join(contexts)
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        messages=[
            {"role": "system", "content": (
                "Answer only from the supplied context. If the answer is not present, "
                "say you do not have enough information. Cite supporting source labels "
                "when they are provided. Do not invent facts.\n\nCONTEXT:\n" + context
            )},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content or ""

# summarizer.py
# Long-document summarizer with target language control (e.g. Chinese / English)

from typing import List
from tqdm import tqdm
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)


def chunk_text(text: str, max_chars: int = 8000) -> List[str]:
    """
    Naive character-based chunking.
    You can replace with a smarter splitter later if needed.
    """
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        chunks.append(text[start:end])
        start = end
    return chunks


def summarize_chunk(
    chunk: str,
    target_language: str = "Chinese",
    model: str = "deepseek-chat",
    temperature: float = 0.2,
) -> str:
    """
    Summarize one chunk into the target language.
    """
    system_prompt = f"""
You are a professional summarizer.

Task:
- Summarize the user-provided text.
- The summary must be written in {target_language}.
- Keep the key technical details, concepts, and definitions.
- Be concise but informative.
"""

    user_content = (
        "Please summarize the following text:\n\n"
        "---------------------\n"
        f"{chunk}\n"
        "---------------------\n"
    )

    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_content},
        ],
    )

    return resp.choices[0].message.content


def summarize_document(
    text: str,
    target_language: str = "Chinese",
    model: str = "deepseek-chat",
    max_chars: int = 8000,
) -> str:
    """
    High-level function:
    - Split long text into chunks
    - Summarize each chunk
    - Combine into a final summary
    - Optionally, do a "summary of summaries" for extra compression
    """
    # 1. Chunk the original text
    chunks = chunk_text(text, max_chars=max_chars)

    # 2. First-pass summaries
    partial_summaries: List[str] = []

    for chunk in tqdm(chunks, desc="Summarizing chunks"):
        s = summarize_chunk(
            chunk=chunk,
            target_language=target_language,
            model=model,
        )
        partial_summaries.append(s)

    if len(partial_summaries) == 1:
        # Only one chunk -> done
        return partial_summaries[0]

    # 3. Second-pass: summarize the summaries into one final summary
    combined = "\n\n".join(partial_summaries)

    final_summary = summarize_chunk(
        chunk=combined,
        target_language=target_language,
        model=model,
    )

    return final_summary

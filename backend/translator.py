#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Long-document translator for Markdown / text using a local Ollama model.

Features:
- Safe chunking (does not break code fences or tables)
- Optional overlap + automatic deduplication
- Translation glossary memory
"""

import argparse
import os
from typing import List, Dict, Tuple
from tqdm import tqdm
import os
from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv() 


# =========================
# 1. GLOSSARY CONFIG
# =========================

# You can edit this dictionary with your own terms.
# Key: original term (source language)
# Value: desired translation (target language)
GLOSSARY: Dict[str, str] = {
    "HyperLuck OS": "HyperLuck OS",
    "Hyperliquid": "Hyperliquid",
    "perpetual futures": "永续合约",
    "on-chain": "链上",
    "off-chain": "链下",
    "agent": "智能体"
    # Add your own...
}


# =========================
# 2. MARKDOWN BLOCK SPLITTING
# =========================

def is_code_fence(line: str) -> bool:
    """Detect lines like ``` or ```python"""
    stripped = line.strip()
    return stripped.startswith("```")


def is_table_line(line: str) -> bool:
    """
    Very simple markdown table detection:
    - contains at least one '|' and is not a code fence
    """
    stripped = line.strip()
    if stripped.startswith("```"):
        return False
    return '|' in stripped


def split_markdown_into_blocks(text: str) -> List[str]:
    """
    Split markdown into structural blocks:
    - code blocks (``` ... ```)
    - tables (consecutive table lines)
    - other text (paragraphs, headings, lists)
    """
    lines = text.splitlines(keepends=True)
    blocks: List[str] = []

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]

        # ---- Code fence block ----
        if is_code_fence(line):
            block_lines = [line]
            i += 1
            # capture until closing fence
            while i < n and not is_code_fence(lines[i]):
                block_lines.append(lines[i])
                i += 1
            if i < n:  # closing fence
                block_lines.append(lines[i])
                i += 1
            blocks.append("".join(block_lines))
            continue

        # ---- Table block ----
        if is_table_line(line):
            block_lines = [line]
            i += 1
            while i < n and is_table_line(lines[i]):
                block_lines.append(lines[i])
                i += 1
            blocks.append("".join(block_lines))
            continue

        # ---- Normal text block ----
        block_lines = [line]
        i += 1
        # group until we hit code/table start or blank line boundary
        while i < n and not is_code_fence(lines[i]) and not is_table_line(lines[i]):
            # we still keep blank lines, just stop when we hit a very different block type
            # but to keep it simple, we just break on new code/table.
            # This keeps paragraphs reasonably grouped.
            if lines[i].strip() == "" and len(block_lines) > 0:
                # End paragraph at double blank-line
                block_lines.append(lines[i])
                i += 1
                break
            block_lines.append(lines[i])
            i += 1

        blocks.append("".join(block_lines))

    return blocks


# =========================
# 3. CHUNKING FROM BLOCKS
# =========================

def build_chunks_from_blocks(
    blocks: List[str],
    max_chars: int = 3000,
    overlap_chars: int = 300,
) -> List[str]:
    """
    Build chunks from structural blocks without breaking them.
    Adds source-text overlap between chunks (for context),
    but we'll dedupe on the translation side.
    """
    chunks: List[str] = []
    current: str = ""

    for block in blocks:
        # If one block alone is bigger than max_chars, we still include it as a single chunk.
        if not current:
            # If empty current, just start with the block
            current = block
            continue

        # If adding this block exceeds max_chars, finalize current chunk
        if len(current) + len(block) > max_chars:
            chunks.append(current)

            # overlap: last overlap_chars from current as prefix for next chunk
            tail = current[-overlap_chars:] if overlap_chars > 0 else ""
            current = tail + block
        else:
            current += block

    if current.strip():
        chunks.append(current)

    return chunks


# =========================
# 4. DEDUPLICATION LOGIC
# =========================

def dedupe_overlap(prev_text: str, new_text: str, max_check: int = 500) -> str:
    """
    Remove overlapping repeated text between prev_text and new_text.
    Check up to max_check characters.
    """
    if not prev_text:
        return new_text

    max_len = min(max_check, len(prev_text), len(new_text))

    # Try longest overlap first
    for i in range(max_len, 0, -1):
        if prev_text.endswith(new_text[:i]):
            return new_text[i:]

    return new_text


# =========================
# 5. OLLAMA CALL
# =========================

def build_glossary_prompt(glossary: Dict[str, str]) -> str:
    if not glossary:
        return ""

    lines = ["Glossary (always use these translations):"]
    for src, tgt in glossary.items():
        lines.append(f'- "{src}" → "{tgt}"')
    return "\n".join(lines)


def translate_chunk_with_deepseek(
    lang: str,
    chunk: str,
    model: str = "deepseek-chat",
    glossary: Dict[str, str] = None,
    prev_translation_tail: str = "",
    temperature: float = 0.0,
) -> str:
    glossary_text = build_glossary_prompt(glossary or {})
    client = OpenAI(api_key=os.getenv('DEEPSEEK_API_KEY'), base_url="https://api.deepseek.com")

    system_prompt = f"""
You are a professional translator. your target language is {lang}

Task:
- Translate the provided text into Chinese.
- Preserve ALL Markdown formatting: headings, lists, code blocks, tables, etc.
- Do NOT summarize or omit anything.
- Do NOT translate code inside ``` ``` fences.
- Keep paragraph breaks, bullet points, numbering exactly as in the source.
- {glossary_text}

output ONLY the translated text and NOTHING else.
"""

    context_instruction = ""
    if prev_translation_tail:
        context_instruction = (
            "Below is the END of the previous translated part (context only). "
            "DO NOT translate or repeat it:\n\n"
            f"{prev_translation_tail[-500:]}\n\n"
        )

    user_content = (
        f"{context_instruction}"
        "Now translate the following text:\n\n"
        "---\n"
        f"{chunk}\n"
        "---\n"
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


# =========================
# 6. MAIN TRANSLATION PIPELINE
# =========================

def translate_document(
    lang: str,
    text: str,
    model: str = "deepseek-chat",    # <-- add this
    max_chars: int = 3000,
    overlap_chars: int = 300,
    glossary: Dict[str, str] = None,
) -> str:
    if glossary is None:
        glossary = {}

    # Step 1: split into structural blocks
    blocks = split_markdown_into_blocks(text)

    # Step 2: build chunks with safe boundaries + overlap
    chunks = build_chunks_from_blocks(
        blocks,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )

    # Step 3: translate chunks with dedupe
    translated_full = ""
    prev_translated = ""

    for chunk in tqdm(chunks, desc="Translating chunks"):
        translated_chunk = translate_chunk_with_deepseek(
            lang,
            chunk,
            glossary=glossary,
            prev_translation_tail=prev_translated,
            temperature=0.0,
        )

        # Deduplicate overlap in translated space
        cleaned = dedupe_overlap(prev_text=translated_full, new_text=translated_chunk)

        translated_full += cleaned
        prev_translated = translated_full[-1000:]  # keep a tail as style context

    return translated_full


# =========================
# 7. CLI
# =========================
if __name__ == "__main__":
    pass
"""Text chunker for the Ammara RAG ingestion pipeline.

PURE module — stdlib only, no I/O, no third-party packages.
Every function is deterministic and trivially unit-testable.

Public API
----------
chunk_text_with_sections(raw) -> list[tuple[str, list[str]]]
    Clean HTML/plain text and return chunks with the nearest heading path.

chunk_text(text, target_tokens, overlap_tokens) -> list[str]
    Split cleaned prose into overlapping word-based chunks.

clean_html(raw) -> str
    Strip HTML tags, scripts, and style blocks to plain text via regex.
    This is a *basic* cleaner sufficient for well-formed government/health
    pages.  It does not handle malformed or adversarial HTML; for production
    ingestion of untrusted pages a full parser (e.g. html.parser or lxml)
    should be substituted.

Token heuristic
---------------
We approximate token count as ``len(word.split()) * 1.3`` (GPT-family
tokenisers average ~1.3 tokens per whitespace-separated word for English
prose).  This is intentionally conservative: real chunks may be slightly
shorter than ``target_tokens`` in token terms, which is safe.
"""
from __future__ import annotations

import re
import unicodedata

# Approximate tokens-per-word ratio for English prose.
_TOKENS_PER_WORD: float = 1.3


def estimate_tokens(text: str) -> int:
    """Return a cheap conservative token estimate for English prose."""
    if not text.strip():
        return 0
    return max(1, int(len(text.split()) * _TOKENS_PER_WORD))


def chunk_text_with_sections(
    raw: str,
    target_tokens: int = 384,
    overlap_tokens: int = 48,
) -> list[tuple[str, list[str]]]:
    """Chunk HTML/plain text while preserving coarse section headings.

    This is intentionally light-weight but materially better than a single
    flat word window: clinical pages often group contraindications, warning
    signs, medication notes, and "when to call a doctor" sections under
    headings.  Returning the nearest heading path lets retrieval and citations
    show where a chunk came from and helps reranking prefer more specific
    sections.
    """
    if not raw:
        return []

    heading_pattern = re.compile(
        r"<h([1-6])\b[^>]*>(.*?)</h\1>",
        flags=re.IGNORECASE | re.DOTALL,
    )
    matches = list(heading_pattern.finditer(raw))
    if not matches:
        return [(chunk, []) for chunk in chunk_text(clean_html(raw), target_tokens, overlap_tokens)]

    chunks: list[tuple[str, list[str]]] = []
    heading_stack: list[tuple[int, str]] = []
    cursor = 0

    def _flush(content: str, path: list[str]) -> None:
        plain = clean_html(content)
        for chunk in chunk_text(plain, target_tokens, overlap_tokens):
            chunks.append((chunk, path.copy()))

    for match in matches:
        _flush(raw[cursor:match.start()], [title for _, title in heading_stack])

        level = int(match.group(1))
        title = clean_html(match.group(2))
        heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
        if title:
            heading_stack.append((level, title))
        cursor = match.end()

    _flush(raw[cursor:], [title for _, title in heading_stack])
    return chunks


def clean_html(raw: str) -> str:
    """Strip HTML tags, scripts, styles, and entities; return plain text.

    Steps applied (in order):
    1. Remove ``<script …>…</script>`` blocks (case-insensitive).
    2. Remove ``<style …>…</style>`` blocks.
    3. Replace block-level tags (div, p, br, li, tr, h1-h6 …) with newlines
       so paragraph structure is preserved as whitespace.
    4. Strip all remaining HTML tags.
    5. Decode common HTML entities (&amp; &lt; &gt; &quot; &nbsp; &#NNN;).
    6. Normalise unicode to NFC and collapse whitespace.

    Note: This is a regex-based cleaner — it is NOT a full HTML parser.
    It is designed for well-formed public-domain / government health pages
    where the HTML is predictable.
    """
    if not raw:
        return ""

    text = raw

    # 1. Remove script blocks.
    text = re.sub(
        r"<script\b[^>]*>.*?</script>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # 2. Remove style blocks.
    text = re.sub(
        r"<style\b[^>]*>.*?</style>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # 3. Replace block-level tags with newlines to preserve paragraph breaks.
    _BLOCK_TAGS = (
        "p", "div", "br", "li", "dt", "dd", "tr", "td", "th",
        "h1", "h2", "h3", "h4", "h5", "h6",
        "article", "section", "header", "footer", "main", "nav",
        "blockquote", "pre",
    )
    block_pattern = r"</?\s*(?:" + "|".join(_BLOCK_TAGS) + r")\b[^>]*>"
    text = re.sub(block_pattern, "\n", text, flags=re.IGNORECASE)

    # 4. Strip all remaining HTML tags.
    text = re.sub(r"<[^>]+>", " ", text)

    # 5. Decode HTML entities.
    text = text.replace("&amp;", "&")
    text = text.replace("&lt;", "<")
    text = text.replace("&gt;", ">")
    text = text.replace("&quot;", '"')
    text = text.replace("&apos;", "'")
    text = text.replace("&nbsp;", " ")
    # Numeric entities: &#NNN; and &#xHH;
    def _decode_entity(m: re.Match[str]) -> str:
        try:
            num = m.group(1)
            code = int(num, 16) if num.startswith(("x", "X")) else int(num)
            return chr(code)
        except (ValueError, OverflowError):
            return ""

    text = re.sub(r"&#([xX]?[0-9a-fA-F]+);", _decode_entity, text)

    # 6. Normalise unicode and collapse whitespace.
    text = unicodedata.normalize("NFC", text)
    # Collapse runs of blank lines to a single newline.
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse horizontal whitespace runs within a line.
    text = re.sub(r"[ \t]+", " ", text)
    # Strip leading/trailing whitespace from each line.
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines).strip()

    return text


def chunk_text(
    text: str,
    target_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[str]:
    """Split *text* into overlapping word-based chunks.

    Algorithm
    ---------
    1. Clean whitespace (collapse runs; strip leading/trailing).
    2. Split on whitespace into a flat word list.
    3. Convert token budget → word budget using the 1.3 tokens/word heuristic:
       ``target_words = int(target_tokens / 1.3)``
       ``overlap_words = int(overlap_tokens / 1.3)``
    4. Slide a window of ``target_words`` over the word list, advancing by
       ``(target_words - overlap_words)`` each step.  This guarantees the
       overlap between consecutive chunks.
    5. Rejoin each window as a single space-separated string.

    Properties
    ----------
    - Deterministic: same input always produces the same output.
    - Never splits mid-word.
    - Returns ``[""]`` for empty / whitespace-only input (caller should filter).
    - Overlap is applied at the token level, not the sentence level; sentences
      may be split across chunk boundaries.  This is intentional — downstream
      embedding models are robust to partial sentences and sentence-level
      splitting is expensive without a full sentence tokeniser.

    Args:
        text:          Plain text to chunk (HTML should be cleaned first).
        target_tokens: Approximate maximum tokens per chunk (default 512).
        overlap_tokens: Approximate token overlap between consecutive chunks
                        (default 64).  Must be < target_tokens.

    Returns:
        List of chunk strings.  Empty list if *text* is empty.
    """
    if not isinstance(text, str):
        raise TypeError(f"chunk_text expects str, got {type(text)!r}")
    if overlap_tokens >= target_tokens:
        raise ValueError(
            f"overlap_tokens ({overlap_tokens}) must be less than "
            f"target_tokens ({target_tokens})"
        )

    # Clean whitespace.
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    words = cleaned.split(" ")

    # Convert token budgets to word budgets (round up to at least 1).
    target_words = max(1, int(target_tokens / _TOKENS_PER_WORD))
    overlap_words = max(0, int(overlap_tokens / _TOKENS_PER_WORD))
    step = max(1, target_words - overlap_words)

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + target_words
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start += step

    return chunks

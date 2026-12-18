#!/usr/bin/env python3
"""Pure (no-pytest) check for chunker.py — run as: python3 tests/check_chunker.py

Exits 0 on success, non-zero on failure.  No external dependencies required.
"""
from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# Path setup — allow running from the repo root or tests/.
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_API_DIR = os.path.dirname(_THIS_DIR)
if _API_DIR not in sys.path:
    sys.path.insert(0, _API_DIR)

from ammara_safety.chunker import chunk_text, clean_html

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ok(name: str) -> None:
    print(f"  PASS  {name}")


def fail(name: str, detail: str) -> None:
    print(f"  FAIL  {name}: {detail}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# chunk_text checks
# ---------------------------------------------------------------------------

def check_chunk_text_respects_size() -> None:
    """Chunks should not exceed approximately target_tokens tokens."""
    # 1000 words @ 1.3 tokens/word ≈ 1300 tokens → target 512 → ~4 chunks.
    text = "maternal health " * 500  # 1000 words
    chunks = chunk_text(text, target_tokens=512, overlap_tokens=64)

    assert len(chunks) >= 2, f"Expected multiple chunks, got {len(chunks)}"

    # Each chunk should be <= target_words + small slack.
    target_words = int(512 / 1.3)
    for i, chunk in enumerate(chunks):
        word_count = len(chunk.split())
        assert word_count <= target_words + 5, (
            f"Chunk {i} has {word_count} words, expected <= {target_words + 5}"
        )
    ok("chunk_text_respects_size")


def check_chunk_text_overlap() -> None:
    """Consecutive chunks must share words (overlap)."""
    # 200 words — enough for 2+ chunks at small target_tokens.
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text(text, target_tokens=64, overlap_tokens=16)

    assert len(chunks) >= 2, f"Expected at least 2 chunks, got {len(chunks)}"

    # The last word of chunk[0] should appear in chunk[1].
    words_0 = set(chunks[0].split())
    words_1 = set(chunks[1].split())
    overlap = words_0 & words_1
    assert overlap, (
        f"No overlap between chunk 0 and chunk 1.\n"
        f"  chunk[0] tail: {chunks[0].split()[-5:]}\n"
        f"  chunk[1] head: {chunks[1].split()[:5]}"
    )
    ok("chunk_text_overlap")


def check_chunk_text_deterministic() -> None:
    """Same input always produces the same output."""
    text = "The quick brown fox jumps over the lazy dog. " * 100
    a = chunk_text(text, target_tokens=128, overlap_tokens=32)
    b = chunk_text(text, target_tokens=128, overlap_tokens=32)
    assert a == b, "chunk_text is not deterministic"
    ok("chunk_text_deterministic")


def check_chunk_text_empty_input() -> None:
    """Empty / whitespace-only input returns []."""
    assert chunk_text("") == [], "Expected [] for empty string"
    assert chunk_text("   \n\t  ") == [], "Expected [] for whitespace-only"
    ok("chunk_text_empty_input")


def check_chunk_text_single_chunk() -> None:
    """Short text fits in one chunk."""
    text = "Folic acid is important during the first trimester."
    chunks = chunk_text(text, target_tokens=512, overlap_tokens=64)
    assert len(chunks) == 1, f"Expected 1 chunk for short text, got {len(chunks)}"
    assert "Folic acid" in chunks[0]
    ok("chunk_text_single_chunk")


def check_chunk_text_no_empty_chunks() -> None:
    """No chunk in the output should be empty."""
    text = "word " * 300
    chunks = chunk_text(text, target_tokens=128, overlap_tokens=32)
    for i, c in enumerate(chunks):
        assert c.strip(), f"Chunk {i} is empty"
    ok("chunk_text_no_empty_chunks")


def check_chunk_overlap_constraint_error() -> None:
    """overlap_tokens >= target_tokens should raise ValueError."""
    try:
        chunk_text("hello world", target_tokens=64, overlap_tokens=64)
        fail("chunk_overlap_constraint_error", "Expected ValueError not raised")
    except ValueError:
        ok("chunk_overlap_constraint_error")


# ---------------------------------------------------------------------------
# clean_html checks
# ---------------------------------------------------------------------------

def check_clean_html_strips_tags() -> None:
    """Basic HTML tags are stripped."""
    html = "<p>Hello <b>world</b></p>"
    result = clean_html(html)
    assert "<" not in result, f"Tags remain in output: {result!r}"
    assert "Hello" in result
    assert "world" in result
    ok("clean_html_strips_tags")


def check_clean_html_removes_scripts() -> None:
    """<script> blocks are removed entirely (not just the tags)."""
    html = "<div>Content</div><script>alert('xss')</script><p>More</p>"
    result = clean_html(html)
    assert "alert" not in result, f"Script content leaked: {result!r}"
    assert "Content" in result
    assert "More" in result
    ok("clean_html_removes_scripts")


def check_clean_html_removes_styles() -> None:
    """<style> blocks are removed entirely."""
    html = "<style>body { color: red; }</style><p>Text here</p>"
    result = clean_html(html)
    assert "color" not in result, f"Style content leaked: {result!r}"
    assert "Text here" in result
    ok("clean_html_removes_styles")


def check_clean_html_decodes_entities() -> None:
    """Common HTML entities are decoded."""
    html = "<p>Folic acid &amp; iron &lt;are&gt; important &mdash; really.</p>"
    result = clean_html(html)
    assert "&amp;" not in result
    assert "&lt;" not in result
    assert "&gt;" not in result
    assert "Folic acid" in result
    ok("clean_html_decodes_entities")


def check_clean_html_empty_input() -> None:
    """Empty input returns empty string."""
    assert clean_html("") == ""
    ok("clean_html_empty_input")


def check_clean_html_plain_text_passthrough() -> None:
    """Plain text (no tags) passes through unchanged modulo whitespace."""
    text = "Maternal health is important for mother and baby."
    result = clean_html(text)
    assert "Maternal health" in result
    assert "mother and baby" in result
    ok("clean_html_plain_text_passthrough")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("check_chunker.py — running pure checks")
    print()

    print("chunk_text:")
    check_chunk_text_respects_size()
    check_chunk_text_overlap()
    check_chunk_text_deterministic()
    check_chunk_text_empty_input()
    check_chunk_text_single_chunk()
    check_chunk_text_no_empty_chunks()
    check_chunk_overlap_constraint_error()

    print()
    print("clean_html:")
    check_clean_html_strips_tags()
    check_clean_html_removes_scripts()
    check_clean_html_removes_styles()
    check_clean_html_decodes_entities()
    check_clean_html_empty_input()
    check_clean_html_plain_text_passthrough()

    print()
    print("All checks passed.")


if __name__ == "__main__":
    main()

"""
test_token_count.py
-------------------
Basic smoke tests for Bhasha-OG:
1. Devanagari sample text reads cleanly as UTF-8.
2. Token counting produces a valid CSV with tokens > 0.
3. Node splitting and index row formatting work for headings and blank lines.
"""

from pathlib import Path
import sys
import pandas as pd
import tiktoken

# Allow importing modules from src/
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from token_count import count_tokens_for_corpus, find_text_files  # noqa: E402
from breakeven import make_index_row, split_into_nodes  # noqa: E402


def test_devanagari_reads_correctly():
    """Verify sample_hi.txt loads in UTF-8 and contains Devanagari characters."""
    hi_path = ROOT_DIR / "data" / "raw_hi" / "sample_hi.txt"
    assert hi_path.exists(), "Missing sample_hi.txt"

    text = hi_path.read_text(encoding="utf-8")
    assert len(text) > 0
    assert len(text.split()) > 50

    # Devanagari Unicode block is U+0900 to U+097F
    has_devanagari = any("\u0900" <= ch <= "\u097f" for ch in text)
    assert has_devanagari, "Expected Devanagari characters in sample_hi.txt"


def test_csv_created_and_tokens_positive(tmp_path):
    """Verify count_tokens_for_corpus creates a CSV with tokens > 0."""
    enc = tiktoken.get_encoding("o200k_base")
    fast_tokenizers = {
        "o200k_base": lambda text: len(enc.encode(text, disallowed_special=()))
    }

    out_csv = tmp_path / "token_counts.csv"
    df = count_tokens_for_corpus(tokenizers=fast_tokenizers, output_csv=out_csv)

    assert out_csv.exists(), "Output CSV was not created"
    loaded = pd.read_csv(out_csv, encoding="utf-8")

    expected_cols = [
        "file",
        "script",
        "chars",
        "words",
        "tokenizer",
        "tokens",
        "tokens_per_word",
    ]
    assert list(loaded.columns) == expected_cols
    assert len(loaded) == len(find_text_files())
    assert (loaded["tokens"] > 0).all()
    assert (loaded["tokens_per_word"] > 0).all()
    assert len(df) == len(loaded)


def test_node_splitting_and_index_row():
    """Verify heading split, blank-line fallback split, and index row format."""
    md_doc = "# First Heading\nWord one two.\n\n## Second Heading\nWord three four."
    md_nodes = split_into_nodes(md_doc)
    assert len(md_nodes) == 2

    plain_doc = "Paragraph one line one.\n\nParagraph two line one."
    plain_nodes = split_into_nodes(plain_doc)
    assert len(plain_nodes) == 2

    row = make_index_row("n1", "one two three four five six seven eight")
    assert row == "n1|one two three four five six"

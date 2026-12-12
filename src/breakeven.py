"""
breakeven.py
------------
Splits each document into nodes and checks the ObjectGraph (.og, arXiv 2604.27820)
break-even thresholds for selective reading:
  - Selective reading saves tokens only if:  T > 4 * k * c
  - Selective reading halves tokens only if: T >= 16 * k * c
  - Read share = (c * n + tokens of k delivered nodes) / T

Where:
  T = total tokens in the document
  n = number of nodes in the document
  c = mean tokens of one index row ("<node id>|<first 6 words of the node>")
  k = number of nodes read (tested for k = 2, 3, 4, 5)
"""

import re
from pathlib import Path
import pandas as pd
from tqdm import tqdm

from token_count import ROOT_DIR, find_text_files, load_tokenizers

OUTPUT_CSV = ROOT_DIR / "results" / "breakeven.csv"
K_VALUES = [2, 3, 4, 5]

# Matches Markdown level-1 (# ) or level-2 (## ) headings at the start of a line
HEADING_RE = re.compile(r"^#{1,2}\s+")


def split_into_nodes(text):
    """
    Split document text into nodes:
    1. If Markdown headings (# or ##) exist, start a new node at each heading.
    2. Otherwise, split at blank lines.
    Returns a list of non-empty node strings.
    """
    lines = text.splitlines()
    has_headings = any(HEADING_RE.match(line.strip()) for line in lines)

    if has_headings:
        nodes = []
        current_lines = []
        for line in lines:
            if HEADING_RE.match(line.strip()) and current_lines:
                chunk = "\n".join(current_lines).strip()
                if chunk:
                    nodes.append(chunk)
                current_lines = [line]
            else:
                current_lines.append(line)
        if current_lines:
            chunk = "\n".join(current_lines).strip()
            if chunk:
                nodes.append(chunk)
        return nodes

    # Fallback: split at one or more blank lines
    chunks = re.split(r"\r?\n\s*\r?\n", text.strip())
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def make_index_row(node_id, node_text):
    """
    Build an index row string in the format:
        "<node id>|<first 6 words of the node>"
    """
    first_six_words = " ".join(node_text.split()[:6])
    return f"{node_id}|{first_six_words}"


def compute_breakeven_for_corpus(tokenizers=None, output_csv=OUTPUT_CSV):
    """
    Compute index-row cost c, break-even thresholds (4kc and 16kc), and
    whether selective reading saves/halves tokens for k = 2, 3, 4, 5.
    Saves results/breakeven.csv and returns the pandas DataFrame.
    """
    if tokenizers is None:
        tokenizers = load_tokenizers()

    text_files = find_text_files()
    if not text_files:
        raise FileNotFoundError(
            "No .txt files found in data/raw_hi, data/raw_hinglish, or data/raw_en."
        )

    rows = []
    for script_name, txt_path in tqdm(text_files, desc="Analyzing break-even"):
        text = txt_path.read_text(encoding="utf-8")
        rel_file = txt_path.relative_to(ROOT_DIR).as_posix()

        nodes = split_into_nodes(text)
        n_nodes = len(nodes)
        index_rows = [
            make_index_row(f"n{i}", node_text)
            for i, node_text in enumerate(nodes, start=1)
        ]

        for tok_name, count_fn in tokenizers.items():
            total_tokens = count_fn(text)
            node_token_counts = [count_fn(node) for node in nodes]
            index_token_counts = [count_fn(row) for row in index_rows]

            # Mean tokens per index row
            c = (
                sum(index_token_counts) / len(index_token_counts)
                if index_token_counts
                else 0.0
            )

            for k in K_VALUES:
                breakeven_4kc = round(4 * k * c, 2)
                halve_16kc = round(16 * k * c, 2)
                saves_tokens = total_tokens > breakeven_4kc
                halves_tokens = total_tokens >= halve_16kc

                # Estimate read share using the first min(k, n_nodes) nodes as delivered nodes
                delivered_k = min(k, n_nodes)
                delivered_tokens = sum(node_token_counts[:delivered_k])
                read_share = (
                    round((c * n_nodes + delivered_tokens) / total_tokens, 4)
                    if total_tokens > 0
                    else 0.0
                )

                rows.append(
                    {
                        "file": rel_file,
                        "script": script_name,
                        "tokenizer": tok_name,
                        "T": total_tokens,
                        "n_nodes": n_nodes,
                        "c": round(c, 2),
                        "k": k,
                        "breakeven_4kc": breakeven_4kc,
                        "halve_16kc": halve_16kc,
                        "saves_tokens": saves_tokens,
                        "halves_tokens": halves_tokens,
                        "read_share": read_share,
                    }
                )

    df = pd.DataFrame(rows)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"\nSaved break-even analysis to: {output_csv}")
    return df


if __name__ == "__main__":
    compute_breakeven_for_corpus()

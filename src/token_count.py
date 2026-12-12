"""
token_count.py
--------------
Counts characters, whitespace words, and subword tokens for every .txt file
in data/raw_hi, data/raw_hinglish, and data/raw_en across multiple tokenizers.

Note: Only tokenizers are downloaded/loaded here — NO model weights are used.
Everything runs on CPU.
"""

from pathlib import Path
import pandas as pd
import tiktoken
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

# Hide noisy sequence-length warnings from transformers when counting long files
hf_logging.set_verbosity_error()

# Project root folder (parent of src/)
ROOT_DIR = Path(__file__).resolve().parent.parent

# Mapping from human-readable script name to data subfolder
DATA_FOLDERS = {
    "Hindi": ROOT_DIR / "data" / "raw_hi",
    "Hinglish": ROOT_DIR / "data" / "raw_hinglish",
    "English": ROOT_DIR / "data" / "raw_en",
}

OUTPUT_CSV = ROOT_DIR / "results" / "token_counts.csv"

# Hugging Face tokenizers to load: (display_name, hf_repo_id, is_optional)
HF_TOKENIZER_SPECS = [
    ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B", False),
    ("sarvamai/sarvam-1", "sarvamai/sarvam-1", False),
    ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B", True),
    ("google/gemma-2-2b", "google/gemma-2-2b", True),
]


def load_tokenizers():
    """
    Load all configured tokenizers (without downloading model weights).
    Returns a dictionary mapping tokenizer_name -> callable(text) -> int token_count.
    Gated or unavailable optional tokenizers are skipped with a clear message.
    """
    tokenizers = {}

    # 1. Load tiktoken o200k_base (OpenAI GPT-4o / o-series tokenizer)
    try:
        enc = tiktoken.get_encoding("o200k_base")
        # disallowed_special=() prevents crashes if a text contains strings like <|endoftext|>
        tokenizers["o200k_base"] = lambda text, e=enc: len(
            e.encode(text, disallowed_special=())
        )
        print("[OK] Loaded tokenizer: o200k_base (tiktoken)")
    except Exception as exc:
        print(f"[SKIP] Could not load tiktoken o200k_base: {exc}")

    # 2. Load Hugging Face tokenizers (only tokenizer files, never model weights)
    for display_name, repo_id, is_optional in HF_TOKENIZER_SPECS:
        try:
            # token=False ensures we never ask for or require a Hugging Face token
            tok = AutoTokenizer.from_pretrained(repo_id, token=False)
            # add_special_tokens=False counts only the actual text tokens (no BOS/EOS)
            tokenizers[display_name] = lambda text, t=tok: len(
                t.encode(text, add_special_tokens=False)
            )
            print(f"[OK] Loaded tokenizer: {display_name}")
        except Exception as exc:
            label = "SKIP (gated/unavailable)" if is_optional else "WARN (failed)"
            first_line = str(exc).splitlines()[0] if str(exc) else repr(exc)
            print(f"[{label}] Skipping {display_name}: {first_line}")

    return tokenizers


def find_text_files():
    """
    Find all UTF-8 .txt files inside data/raw_hi, data/raw_hinglish, data/raw_en.
    Returns a list of (script_name, Path) tuples.
    """
    files = []
    for script_name, folder in DATA_FOLDERS.items():
        if not folder.exists():
            continue
        for txt_path in sorted(folder.glob("*.txt")):
            files.append((script_name, txt_path))
    return files


def count_tokens_for_corpus(tokenizers=None, output_csv=OUTPUT_CSV):
    """
    Read every .txt file, count chars, words, and tokens per tokenizer,
    and save the table to results/token_counts.csv.
    Returns the resulting pandas DataFrame.
    """
    if tokenizers is None:
        tokenizers = load_tokenizers()

    text_files = find_text_files()
    if not text_files:
        raise FileNotFoundError(
            "No .txt files found in data/raw_hi, data/raw_hinglish, or data/raw_en."
        )

    rows = []
    for script_name, txt_path in tqdm(text_files, desc="Counting tokens"):
        # Always read as UTF-8 so Devanagari characters load properly on Windows
        text = txt_path.read_text(encoding="utf-8")
        chars = len(text)
        words = len(text.split())
        rel_file = txt_path.relative_to(ROOT_DIR).as_posix()

        for tok_name, count_fn in tokenizers.items():
            tok_count = count_fn(text)
            tokens_per_word = round(tok_count / words, 4) if words > 0 else 0.0
            rows.append(
                {
                    "file": rel_file,
                    "script": script_name,
                    "chars": chars,
                    "words": words,
                    "tokenizer": tok_name,
                    "tokens": tok_count,
                    "tokens_per_word": tokens_per_word,
                }
            )

    df = pd.DataFrame(
        rows,
        columns=[
            "file",
            "script",
            "chars",
            "words",
            "tokenizer",
            "tokens",
            "tokens_per_word",
        ],
    )
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"\nSaved token counts to: {output_csv}")
    return df


if __name__ == "__main__":
    count_tokens_for_corpus()

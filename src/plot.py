"""
plot.py
-------
Generates two summary PNG charts inside results/:
1. results/tokens_per_word.png : Bar chart of mean tokens_per_word by tokenizer and script.
2. results/breakeven_4kc.png   : Bar chart of break-even length (4kc) by tokenizer (for k=2,3,4,5).
"""

from pathlib import Path
import matplotlib
import pandas as pd

# Use non-interactive backend so plotting works cleanly without opening GUI windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
TOKEN_COUNTS_CSV = RESULTS_DIR / "token_counts.csv"
BREAKEVEN_CSV = RESULTS_DIR / "breakeven.csv"


def plot_tokens_per_word(csv_path=TOKEN_COUNTS_CSV, out_path=RESULTS_DIR / "tokens_per_word.png"):
    """
    Create a grouped bar chart of mean tokens_per_word by tokenizer and script.
    """
    df = pd.read_csv(csv_path, encoding="utf-8")
    pivot = df.pivot_table(
        index="tokenizer",
        columns="script",
        values="tokens_per_word",
        aggfunc="mean",
    )

    # Keep a consistent script order if all three are present
    preferred_order = [s for s in ["English", "Hinglish", "Hindi"] if s in pivot.columns]
    other_cols = [c for c in pivot.columns if c not in preferred_order]
    pivot = pivot[preferred_order + other_cols]

    ax = pivot.plot(kind="bar", figsize=(9, 5), rot=15, edgecolor="black", linewidth=0.6)
    ax.set_title("Tokens per Word by Tokenizer and Script", fontsize=13, fontweight="bold")
    ax.set_xlabel("Tokenizer", fontsize=11)
    ax.set_ylabel("Tokens per Word", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Script")

    # Add value labels on top of each bar
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)

    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved chart: {out_path}")


def plot_breakeven_4kc(csv_path=BREAKEVEN_CSV, out_path=RESULTS_DIR / "breakeven_4kc.png"):
    """
    Create a grouped bar chart of mean break-even document length (4kc tokens)
    by tokenizer for each k in {2, 3, 4, 5}.
    """
    df = pd.read_csv(csv_path, encoding="utf-8")
    pivot = df.pivot_table(
        index="tokenizer",
        columns="k",
        values="breakeven_4kc",
        aggfunc="mean",
    )
    pivot.columns = [f"k={k}" for k in pivot.columns]

    ax = pivot.plot(kind="bar", figsize=(9, 5), rot=15, edgecolor="black", linewidth=0.6)
    ax.set_title(
        "Selective Reading Break-Even Length (4kc) by Tokenizer",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Tokenizer", fontsize=11)
    ax.set_ylabel("Break-Even Length 4kc (tokens)", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Nodes Read (k)")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=2, fontsize=8)

    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved chart: {out_path}")


def main():
    plot_tokens_per_word()
    plot_breakeven_4kc()


if __name__ == "__main__":
    main()

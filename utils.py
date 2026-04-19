"""
utils.py — Helper / Utility Functions
======================================
Data loading, preprocessing, result formatting, and plotting helpers.
"""

import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for Flask/threads)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator

from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.preprocessing import StandardScaler, LabelEncoder


# ─────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────

BUILTIN_DATASETS = {
    "Breast Cancer (569 samples, 30 features)": "breast_cancer",
    "Iris (150 samples, 4 features)": "iris",
    "Wine (178 samples, 13 features)": "wine",
}


def load_builtin(name: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    """
    Load a scikit-learn built-in dataset.

    Returns
    -------
    (df_preview, X, y, feature_names)
    """
    loaders = {
        "breast_cancer": load_breast_cancer,
        "iris": load_iris,
        "wine": load_wine,
    }
    dataset = loaders[name]()
    X = dataset.data
    y = dataset.target
    feature_names = list(dataset.feature_names)
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    return df, X, y, feature_names


def load_csv(file_obj, target_column: str | None = None
             ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    """
    Load a user-supplied CSV file.

    Parameters
    ----------
    file_obj      : file-like object (werkzeug FileStorage or BytesIO)
    target_column : name of the target column; if None, uses the last column

    Returns
    -------
    (df_preview, X, y, feature_names)

    Raises
    ------
    ValueError on bad data
    """
    try:
        df = pd.read_csv(file_obj)
    except Exception as exc:
        raise ValueError(f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Uploaded CSV is empty.")

    # Determine target column
    target_col = target_column if target_column and target_column in df.columns else df.columns[-1]

    # Separate features and target
    feature_cols = [c for c in df.columns if c != target_col]
    if not feature_cols:
        raise ValueError("CSV must have at least one feature column besides the target.")

    # Keep only numeric feature columns
    X_df = df[feature_cols].select_dtypes(include=[np.number])
    if X_df.empty:
        raise ValueError("No numeric feature columns found in the CSV.")

    X_df = X_df.fillna(X_df.mean())      # impute missing values with column mean
    X = X_df.values

    # Encode target labels
    y_raw = df[target_col].values
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    feature_names = list(X_df.columns)
    return df.head(10), X, y, feature_names


# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────

def preprocess(X: np.ndarray) -> np.ndarray:
    """Standard-scale the feature matrix."""
    scaler = StandardScaler()
    return scaler.fit_transform(X)


# ─────────────────────────────────────────────
# Result summarisation
# ─────────────────────────────────────────────

def summarise_results(result: dict, feature_names: list[str]) -> dict:
    """
    Convert raw optimizer output into a human-readable summary dict.

    Parameters
    ----------
    result        : dict returned by any optimizer's .run()
    feature_names : original feature names

    Returns
    -------
    summary dict ready for JSON serialisation
    """
    chromosome = result["best_chromosome"]
    selected_idx = np.where(chromosome == 1)[0].tolist()
    removed_idx  = np.where(chromosome == 0)[0].tolist()

    selected_features = [feature_names[i] for i in selected_idx]
    removed_features  = [feature_names[i] for i in removed_idx]

    n_total    = len(feature_names)
    n_selected = len(selected_features)
    n_removed  = n_total - n_selected
    reduction  = (n_removed / n_total) * 100 if n_total > 0 else 0.0

    return {
        "method":            result["method"],
        "best_fitness":      round(float(result["best_fitness"]), 6),
        "best_accuracy":     round(float(result["best_accuracy"]) * 100, 2),
        "n_total_features":  n_total,
        "n_selected":        n_selected,
        "n_removed":         n_removed,
        "reduction_pct":     round(reduction, 1),
        "selected_features": selected_features,
        "removed_features":  removed_features,
        "fitness_history":   [round(f, 6) for f in result["fitness_history"]],
        "accuracy_history":  [round(a * 100, 2) for a in result["accuracy_history"]],
        "ga_generations":    result.get("ga_generations"),   # Hybrid only
    }


# ─────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────

PALETTE = {
    "GA":            "#4FC3F7",   # sky blue
    "PSO":           "#FFB74D",   # amber
    "Hybrid GA-PSO": "#81C784",   # green
    "accent":        "#F06292",   # pink
    "bg":            "#1A1A2E",
    "panel":         "#16213E",
    "text":          "#E0E0E0",
    "grid":          "#2A2A4A",
}


def _set_dark_style(fig, ax):
    """Apply a consistent dark theme to a matplotlib figure."""
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])
    ax.tick_params(colors=PALETTE["text"], labelsize=9)
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.title.set_color(PALETTE["text"])
    ax.spines[:].set_color(PALETTE["grid"])
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6, linestyle="--")


def plot_fitness_history(summaries: list[dict]) -> str:
    """
    Line chart: Fitness vs Iterations for one or more methods.

    Parameters
    ----------
    summaries : list of summary dicts (from summarise_results)

    Returns
    -------
    Base-64 PNG string
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))
    _set_dark_style(fig, ax)

    for s in summaries:
        method = s["method"]
        color  = PALETTE.get(method, "#FFFFFF")
        hist   = s["fitness_history"]
        iters  = range(1, len(hist) + 1)
        ax.plot(iters, hist, label=method, color=color,
                linewidth=2.2, marker="o", markersize=3)

        # Mark GA→PSO transition for Hybrid
        if s.get("ga_generations"):
            g = s["ga_generations"]
            ax.axvline(x=g, color=color, linestyle=":", linewidth=1.5, alpha=0.7)
            ax.text(g + 0.3, min(hist) + 0.002, "PSO↑", color=color, fontsize=8)

    ax.set_xlabel("Iteration / Generation", fontsize=10)
    ax.set_ylabel("Best Fitness", fontsize=10)
    ax.set_title("Fitness Convergence", fontsize=12, fontweight="bold")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["grid"],
              labelcolor=PALETTE["text"], fontsize=9)
    plt.tight_layout()
    return _fig_to_b64(fig)


def plot_feature_summary(summaries: list[dict]) -> str:
    """
    Grouped bar chart: selected vs removed features per method.

    Returns base-64 PNG.
    """
    methods    = [s["method"] for s in summaries]
    selected   = [s["n_selected"] for s in summaries]
    removed    = [s["n_removed"]  for s in summaries]

    x = np.arange(len(methods))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    _set_dark_style(fig, ax)

    bars1 = ax.bar(x - width / 2, selected, width, label="Selected",
                   color=PALETTE["Hybrid GA-PSO"], alpha=0.85)
    bars2 = ax.bar(x + width / 2, removed,  width, label="Removed",
                   color=PALETTE["accent"],        alpha=0.85)

    # Value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(int(bar.get_height())), ha="center", va="bottom",
                color=PALETTE["text"], fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(int(bar.get_height())), ha="center", va="bottom",
                color=PALETTE["text"], fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9)
    ax.set_ylabel("Feature Count", fontsize=10)
    ax.set_title("Feature Selection Summary", fontsize=12, fontweight="bold")
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["grid"],
              labelcolor=PALETTE["text"], fontsize=9)
    plt.tight_layout()
    return _fig_to_b64(fig)


def plot_accuracy_comparison(summaries: list[dict]) -> str:
    """
    Horizontal bar chart comparing best accuracy across methods.

    Returns base-64 PNG.
    """
    methods    = [s["method"]       for s in summaries]
    accuracies = [s["best_accuracy"] for s in summaries]
    colors     = [PALETTE.get(m, "#FFFFFF") for m in methods]

    fig, ax = plt.subplots(figsize=(7, max(3, len(methods) * 1.1)))
    _set_dark_style(fig, ax)

    bars = ax.barh(methods, accuracies, color=colors, alpha=0.85)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{acc:.2f}%", va="center", ha="left",
                color=PALETTE["text"], fontsize=10)

    ax.set_xlim(0, 105)
    ax.set_xlabel("Accuracy (%)", fontsize=10)
    ax.set_title("Accuracy Comparison", fontsize=12, fontweight="bold")
    plt.tight_layout()
    return _fig_to_b64(fig)


def plot_accuracy_history(summaries: list[dict]) -> str:
    """
    Line chart: Accuracy improvement over iterations.

    Returns base-64 PNG.
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))
    _set_dark_style(fig, ax)

    for s in summaries:
        method = s["method"]
        color  = PALETTE.get(method, "#FFFFFF")
        hist   = s["accuracy_history"]
        ax.plot(range(1, len(hist) + 1), hist, label=method,
                color=color, linewidth=2.2, marker="s", markersize=3)

    ax.set_xlabel("Iteration", fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_title("Accuracy Improvement over Iterations", fontsize=12, fontweight="bold")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["grid"],
              labelcolor=PALETTE["text"], fontsize=9)
    plt.tight_layout()
    return _fig_to_b64(fig)


# ─────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────

def _fig_to_b64(fig: plt.Figure) -> str:
    """Serialise a matplotlib figure to a base-64 PNG data-URI."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

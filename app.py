"""
app.py — Flask Entry Point
===========================
Runs the Hybrid GA-PSO web application.
Routes:
  GET  /          → main UI
  POST /run       → execute optimization, return JSON results
  GET  /datasets  → list built-in datasets
"""

import os
import sys
import json
import traceback
import io

from flask import (
    Flask, render_template, request, jsonify, send_from_directory
)

# ── Add project root to sys.path so local modules resolve ────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from ga_pso import GeneticAlgorithm, PSO, HybridGAPSO
from fitness import compute_fitness
from utils import (
    load_builtin, load_csv, preprocess, summarise_results,
    BUILTIN_DATASETS,
    plot_fitness_history, plot_feature_summary,
    plot_accuracy_comparison, plot_accuracy_history,
)

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB upload limit


# ═════════════════════════════════════════════════════════════════════════════
#  Routes
# ═════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Serve the main UI page."""
    return render_template("index.html", datasets=list(BUILTIN_DATASETS.keys()))


@app.route("/datasets")
def datasets():
    """Return list of built-in dataset display names."""
    return jsonify(list(BUILTIN_DATASETS.keys()))


@app.route("/run", methods=["POST"])
def run_optimization():
    """
    Execute optimization and return JSON with results + chart images.

    Expected form fields:
      data_source     : 'builtin' | 'upload'
      dataset_name    : display name (if builtin)
      file            : CSV file (if upload)
      target_column   : optional (if upload)
      pop_size        : int
      n_generations   : int
      alpha           : float   (accuracy weight)
      mutation_rate   : float
      w               : float   (PSO inertia)
      c1              : float   (PSO cognitive)
      c2              : float   (PSO social)
      classifier      : 'logistic' | 'svm'
      methods         : JSON list e.g. ["GA","PSO","Hybrid GA-PSO"]
    """
    try:
        # ── Parse hyper-parameters ────────────────────────────────────────────
        pop_size      = int(request.form.get("pop_size",      20))
        n_generations = int(request.form.get("n_generations", 30))
        alpha         = float(request.form.get("alpha",        0.9))
        mutation_rate = float(request.form.get("mutation_rate",0.01))
        w             = float(request.form.get("w",            0.7))
        c1            = float(request.form.get("c1",           1.5))
        c2            = float(request.form.get("c2",           1.5))
        classifier    = request.form.get("classifier", "logistic")
        methods_raw   = request.form.get("methods",    '["Hybrid GA-PSO"]')
        methods       = json.loads(methods_raw)

        # Clamp values to sensible ranges
        pop_size      = max(5,   min(pop_size,      200))
        n_generations = max(5,   min(n_generations, 200))
        alpha         = max(0.0, min(alpha,          1.0))
        mutation_rate = max(0.0, min(mutation_rate,  0.5))

        # ── Load dataset ──────────────────────────────────────────────────────
        data_source = request.form.get("data_source", "builtin")

        if data_source == "upload":
            if "file" not in request.files or request.files["file"].filename == "":
                return jsonify({"error": "No CSV file uploaded."}), 400
            file_obj      = request.files["file"]
            target_column = request.form.get("target_column", None) or None
            df_preview, X, y, feature_names = load_csv(file_obj, target_column)
        else:
            dataset_name = request.form.get("dataset_name",
                                            list(BUILTIN_DATASETS.keys())[0])
            key = BUILTIN_DATASETS.get(dataset_name)
            if key is None:
                return jsonify({"error": f"Unknown dataset '{dataset_name}'."}), 400
            df_preview, X, y, feature_names = load_builtin(key)

        # Standardise features
        X = preprocess(X)

        # Dataset meta
        n_samples, n_features = X.shape

        # ── Run selected optimizers ───────────────────────────────────────────
        summaries = []
        for method in methods:
            optimizer = _build_optimizer(
                method, pop_size, n_generations, alpha,
                mutation_rate, w, c1, c2, classifier
            )
            if optimizer is None:
                continue

            raw_result = optimizer.run(X, y)
            summaries.append(summarise_results(raw_result, feature_names))

        if not summaries:
            return jsonify({"error": "No valid optimization method selected."}), 400

        # ── Generate plots ────────────────────────────────────────────────────
        plots = {
            "fitness_history":   plot_fitness_history(summaries),
            "feature_summary":   plot_feature_summary(summaries),
            "accuracy_history":  plot_accuracy_history(summaries),
        }
        if len(summaries) > 1:
            plots["accuracy_comparison"] = plot_accuracy_comparison(summaries)

        # ── Assemble response ─────────────────────────────────────────────────
        return jsonify({
            "success":       True,
            "n_samples":     n_samples,
            "n_features":    n_features,
            "feature_names": feature_names,
            "summaries":     summaries,
            "plots":         plots,
            "df_preview":    df_preview.to_html(
                classes="preview-table", border=0, index=False,
                max_rows=10
            ),
        })

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception:
        tb = traceback.format_exc()
        app.logger.error(tb)
        return jsonify({"error": "Internal server error. Check the console for details."}), 500


# ═════════════════════════════════════════════════════════════════════════════
#  Helper: optimizer factory
# ═════════════════════════════════════════════════════════════════════════════

def _build_optimizer(method, pop_size, n_generations, alpha,
                     mutation_rate, w, c1, c2, classifier):
    """Instantiate the correct optimizer class."""
    common = dict(
        pop_size=pop_size, alpha=alpha,
        classifier_name=classifier, random_state=42,
    )
    if method == "GA":
        return GeneticAlgorithm(
            n_generations=n_generations,
            mutation_rate=mutation_rate,
            **common,
        )
    elif method == "PSO":
        return PSO(
            n_iter=n_generations, w=w, c1=c1, c2=c2,
            **common,
        )
    elif method == "Hybrid GA-PSO":
        return HybridGAPSO(
            n_generations=n_generations,
            mutation_rate=mutation_rate,
            w=w, c1=c1, c2=c2,
            **common,
        )
    return None


# ═════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🚀  Hybrid GA-PSO Feature Selector running at http://localhost:{port}\n")
    app.run(debug=True, port=port, host="0.0.0.0")

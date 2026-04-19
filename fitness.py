"""
fitness.py — Fitness Evaluation Module
=======================================
Computes the fitness of a binary feature-selection vector using:
    Fitness = alpha * Accuracy + (1 - alpha) * (1 - selected / total)

Supports Logistic Regression and SVM classifiers.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.exceptions import ConvergenceWarning
import warnings

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ─────────────────────────────────────────────
# Classifier factory
# ─────────────────────────────────────────────

def get_classifier(name: str, random_state: int = 42):
    """
    Return a scikit-learn classifier by name.

    Parameters
    ----------
    name         : 'logistic' | 'svm'
    random_state : reproducibility seed

    Returns
    -------
    Estimator object
    """
    name = name.lower().strip()
    if name in ("logistic", "lr", "logistic regression"):
        return LogisticRegression(max_iter=1000, random_state=random_state)
    elif name in ("svm", "svc", "support vector machine"):
        return SVC(kernel="rbf", random_state=random_state)
    else:
        raise ValueError(f"Unknown classifier '{name}'. Choose 'logistic' or 'svm'.")


# ─────────────────────────────────────────────
# Core fitness computation
# ─────────────────────────────────────────────

def compute_fitness(
    chromosome: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    classifier_name: str = "logistic",
    alpha: float = 0.9,
    cv_folds: int = 3,
    random_state: int = 42,
) -> tuple[float, float]:
    """
    Evaluate the fitness of a binary feature-selection vector.

    Parameters
    ----------
    chromosome      : 1-D binary array (length = n_features)
    X               : Feature matrix  (n_samples × n_features)
    y               : Target labels   (n_samples,)
    classifier_name : 'logistic' or 'svm'
    alpha           : Weight for accuracy term  (default 0.9)
    cv_folds        : Number of cross-validation folds
    random_state    : Random seed

    Returns
    -------
    (fitness_score, accuracy)  — both in [0, 1]
    """
    selected_indices = np.where(chromosome == 1)[0]
    n_total = len(chromosome)
    n_selected = len(selected_indices)

    # ── Edge case: no features selected ──────────────────────────────────────
    if n_selected == 0:
        return 0.0, 0.0

    X_subset = X[:, selected_indices]
    clf = get_classifier(classifier_name, random_state)

    # Cross-validated accuracy
    try:
        scores = cross_val_score(clf, X_subset, y, cv=cv_folds, scoring="accuracy")
        accuracy = float(np.mean(scores))
    except Exception:
        accuracy = 0.0

    # Feature-reduction bonus  (fewer features → higher bonus)
    reduction_ratio = 1.0 - (n_selected / n_total)

    # Combined fitness
    fitness = alpha * accuracy + (1.0 - alpha) * reduction_ratio
    return fitness, accuracy


# ─────────────────────────────────────────────
# Batch evaluation helper
# ─────────────────────────────────────────────

def evaluate_population(
    population: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    classifier_name: str = "logistic",
    alpha: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate all individuals in a population.

    Returns
    -------
    fitness_scores : shape (pop_size,)
    accuracies     : shape (pop_size,)
    """
    n = len(population)
    fitness_scores = np.zeros(n)
    accuracies = np.zeros(n)

    for i, chromosome in enumerate(population):
        fitness_scores[i], accuracies[i] = compute_fitness(
            chromosome, X, y, classifier_name, alpha
        )

    return fitness_scores, accuracies

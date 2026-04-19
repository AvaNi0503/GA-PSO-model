"""
ga_pso.py — Hybrid GA + PSO Algorithm for Feature Selection
=============================================================
Implements three optimizers that share the same interface:
  • GeneticAlgorithm  – pure GA
  • PSO               – pure binary PSO
  • HybridGAPSO       – GA phase followed by PSO refinement

Each optimizer exposes:
    optimizer.run(X, y) → results_dict
"""

import numpy as np
from fitness import compute_fitness, evaluate_population


# ══════════════════════════════════════════════════════════════
#  Utility helpers
# ══════════════════════════════════════════════════════════════

def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid for binary PSO velocity mapping."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _random_population(pop_size: int, n_features: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a random binary population matrix (pop_size × n_features)."""
    return rng.integers(0, 2, size=(pop_size, n_features)).astype(float)


def _tournament_selection(population: np.ndarray, fitness: np.ndarray,
                           tournament_size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Tournament selection: pick `tournament_size` random individuals,
    return the index of the fittest.
    """
    candidates = rng.choice(len(population), size=tournament_size, replace=False)
    best_idx = candidates[np.argmax(fitness[candidates])]
    return population[best_idx].copy()


def _single_point_crossover(parent1: np.ndarray, parent2: np.ndarray,
                              rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Single-point crossover producing two children."""
    n = len(parent1)
    point = rng.integers(1, n)          # cut point in [1, n-1]
    child1 = np.concatenate([parent1[:point], parent2[point:]])
    child2 = np.concatenate([parent2[:point], parent1[point:]])
    return child1, child2


def _mutate(chromosome: np.ndarray, mutation_rate: float,
            rng: np.random.Generator) -> np.ndarray:
    """Bit-flip mutation: each bit flips with probability `mutation_rate`."""
    mask = rng.random(len(chromosome)) < mutation_rate
    mutated = chromosome.copy()
    mutated[mask] = 1.0 - mutated[mask]   # flip 0→1 or 1→0
    return mutated


# ══════════════════════════════════════════════════════════════
#  Genetic Algorithm
# ══════════════════════════════════════════════════════════════

class GeneticAlgorithm:
    """
    Pure Genetic Algorithm for binary feature selection.

    Parameters
    ----------
    pop_size        : Number of individuals
    n_generations   : Maximum generations
    mutation_rate   : Probability of each bit flipping
    tournament_size : Competitors in tournament selection
    alpha           : Fitness weight for accuracy
    classifier_name : 'logistic' or 'svm'
    random_state    : Reproducibility seed
    """

    def __init__(
        self,
        pop_size: int = 20,
        n_generations: int = 30,
        mutation_rate: float = 0.01,
        tournament_size: int = 3,
        alpha: float = 0.9,
        classifier_name: str = "logistic",
        random_state: int = 42,
    ):
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.alpha = alpha
        self.classifier_name = classifier_name
        self.rng = np.random.default_rng(random_state)

    # ── Public interface ──────────────────────────────────────

    def run(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Execute the GA.

        Returns
        -------
        dict with keys:
          best_chromosome, best_fitness, best_accuracy,
          fitness_history, accuracy_history, method
        """
        n_features = X.shape[1]
        population = _random_population(self.pop_size, n_features, self.rng)

        fitness_history = []
        accuracy_history = []
        best_chromosome = None
        best_fitness = -np.inf

        for gen in range(self.n_generations):
            # ── Evaluate ──────────────────────────────────────
            fitness_scores, accuracies = evaluate_population(
                population, X, y, self.classifier_name, self.alpha
            )

            # ── Track global best ─────────────────────────────
            gen_best_idx = np.argmax(fitness_scores)
            if fitness_scores[gen_best_idx] > best_fitness:
                best_fitness = fitness_scores[gen_best_idx]
                best_chromosome = population[gen_best_idx].copy()

            fitness_history.append(best_fitness)
            accuracy_history.append(float(accuracies[gen_best_idx]))

            # ── Elitism: carry best individual forward ────────
            new_population = [best_chromosome.copy()]

            # ── Generate offspring ────────────────────────────
            while len(new_population) < self.pop_size:
                p1 = _tournament_selection(population, fitness_scores,
                                           self.tournament_size, self.rng)
                p2 = _tournament_selection(population, fitness_scores,
                                           self.tournament_size, self.rng)
                c1, c2 = _single_point_crossover(p1, p2, self.rng)
                c1 = _mutate(c1, self.mutation_rate, self.rng)
                c2 = _mutate(c2, self.mutation_rate, self.rng)
                new_population.append(c1)
                if len(new_population) < self.pop_size:
                    new_population.append(c2)

            population = np.array(new_population)

        return {
            "best_chromosome": best_chromosome,
            "best_fitness": best_fitness,
            "best_accuracy": float(np.max(accuracy_history)),
            "fitness_history": fitness_history,
            "accuracy_history": accuracy_history,
            "method": "GA",
        }


# ══════════════════════════════════════════════════════════════
#  Particle Swarm Optimization (Binary PSO)
# ══════════════════════════════════════════════════════════════

class PSO:
    """
    Binary PSO for feature selection.

    Velocity update rule:
        v(t+1) = w*v(t) + c1*r1*(pBest - x) + c2*r2*(gBest - x)
    Position update (sigmoid + Bernoulli):
        x(t+1) = 1  if uniform(0,1) < sigmoid(v(t+1))  else 0

    Parameters
    ----------
    pop_size    : Swarm size (number of particles)
    n_iter      : Number of iterations
    w           : Inertia weight
    c1          : Cognitive coefficient (personal best)
    c2          : Social coefficient   (global best)
    alpha       : Fitness weight for accuracy
    classifier_name : 'logistic' or 'svm'
    random_state    : Seed
    """

    def __init__(
        self,
        pop_size: int = 20,
        n_iter: int = 30,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        alpha: float = 0.9,
        classifier_name: str = "logistic",
        random_state: int = 42,
    ):
        self.pop_size = pop_size
        self.n_iter = n_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.alpha = alpha
        self.classifier_name = classifier_name
        self.rng = np.random.default_rng(random_state)

    def run(self, X: np.ndarray, y: np.ndarray) -> dict:
        n_features = X.shape[1]

        # ── Initialise positions and velocities ───────────────
        positions = _random_population(self.pop_size, n_features, self.rng)
        velocities = self.rng.uniform(-4, 4, size=(self.pop_size, n_features))

        # Personal bests
        pBest_pos = positions.copy()
        pBest_fit = np.full(self.pop_size, -np.inf)

        # Global best
        gBest_pos = None
        gBest_fit = -np.inf

        fitness_history = []
        accuracy_history = []

        for iteration in range(self.n_iter):
            # ── Evaluate swarm ────────────────────────────────
            fitness_scores, accuracies = evaluate_population(
                positions, X, y, self.classifier_name, self.alpha
            )

            # ── Update personal bests ─────────────────────────
            improved = fitness_scores > pBest_fit
            pBest_fit = np.where(improved, fitness_scores, pBest_fit)
            pBest_pos[improved] = positions[improved]

            # ── Update global best ────────────────────────────
            gen_best_idx = np.argmax(fitness_scores)
            if fitness_scores[gen_best_idx] > gBest_fit:
                gBest_fit = fitness_scores[gen_best_idx]
                gBest_pos = positions[gen_best_idx].copy()

            fitness_history.append(gBest_fit)
            accuracy_history.append(float(accuracies[gen_best_idx]))

            # ── Update velocities & positions ─────────────────
            r1 = self.rng.random((self.pop_size, n_features))
            r2 = self.rng.random((self.pop_size, n_features))

            velocities = (
                self.w * velocities
                + self.c1 * r1 * (pBest_pos - positions)
                + self.c2 * r2 * (gBest_pos - positions)
            )

            # Sigmoid → Bernoulli sampling for binary positions
            prob = _sigmoid(velocities)
            positions = (self.rng.random((self.pop_size, n_features)) < prob).astype(float)

        return {
            "best_chromosome": gBest_pos,
            "best_fitness": gBest_fit,
            "best_accuracy": float(np.max(accuracy_history)),
            "fitness_history": fitness_history,
            "accuracy_history": accuracy_history,
            "method": "PSO",
        }


# ══════════════════════════════════════════════════════════════
#  Hybrid GA-PSO
# ══════════════════════════════════════════════════════════════

class HybridGAPSO:
    """
    Hybrid GA-PSO: GA evolves the population for the first half of
    iterations to explore the search space broadly; PSO then refines
    the solution using the GA population as the initial swarm.

    Parameters
    ----------
    pop_size        : Population / swarm size
    n_generations   : Total iterations (split between GA and PSO)
    ga_ratio        : Fraction of iterations assigned to GA (default 0.5)
    mutation_rate   : GA mutation probability
    tournament_size : GA tournament size
    w               : PSO inertia weight
    c1              : PSO cognitive coefficient
    c2              : PSO social coefficient
    alpha           : Fitness weight for accuracy
    classifier_name : 'logistic' or 'svm'
    random_state    : Seed
    """

    def __init__(
        self,
        pop_size: int = 20,
        n_generations: int = 30,
        ga_ratio: float = 0.5,
        mutation_rate: float = 0.01,
        tournament_size: int = 3,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        alpha: float = 0.9,
        classifier_name: str = "logistic",
        random_state: int = 42,
    ):
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.ga_ratio = ga_ratio
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.alpha = alpha
        self.classifier_name = classifier_name
        self.rng = np.random.default_rng(random_state)

    # ── Internal GA phase ─────────────────────────────────────

    def _ga_phase(self, population, X, y, n_gen):
        """Run n_gen generations of GA, return evolved population + history."""
        fitness_history = []
        accuracy_history = []
        best_chromosome = None
        best_fitness = -np.inf

        for _ in range(n_gen):
            fitness_scores, accuracies = evaluate_population(
                population, X, y, self.classifier_name, self.alpha
            )
            gen_best_idx = np.argmax(fitness_scores)
            if fitness_scores[gen_best_idx] > best_fitness:
                best_fitness = fitness_scores[gen_best_idx]
                best_chromosome = population[gen_best_idx].copy()

            fitness_history.append(best_fitness)
            accuracy_history.append(float(accuracies[gen_best_idx]))

            # Elitism + offspring
            new_population = [best_chromosome.copy()]
            while len(new_population) < self.pop_size:
                p1 = _tournament_selection(population, fitness_scores,
                                           self.tournament_size, self.rng)
                p2 = _tournament_selection(population, fitness_scores,
                                           self.tournament_size, self.rng)
                c1, c2 = _single_point_crossover(p1, p2, self.rng)
                c1 = _mutate(c1, self.mutation_rate, self.rng)
                c2 = _mutate(c2, self.mutation_rate, self.rng)
                new_population.append(c1)
                if len(new_population) < self.pop_size:
                    new_population.append(c2)

            population = np.array(new_population)

        return population, fitness_history, accuracy_history, best_chromosome, best_fitness

    # ── Internal PSO phase ────────────────────────────────────

    def _pso_phase(self, population, X, y, n_iter, init_best, init_best_fit):
        """Run n_iter PSO iterations starting from the GA population."""
        n_features = X.shape[1]
        positions = population.copy()
        velocities = self.rng.uniform(-4, 4, size=(self.pop_size, n_features))

        pBest_pos = positions.copy()
        pBest_fit = np.full(self.pop_size, -np.inf)

        gBest_pos = init_best.copy()
        gBest_fit = init_best_fit

        fitness_history = []
        accuracy_history = []

        for _ in range(n_iter):
            fitness_scores, accuracies = evaluate_population(
                positions, X, y, self.classifier_name, self.alpha
            )

            improved = fitness_scores > pBest_fit
            pBest_fit = np.where(improved, fitness_scores, pBest_fit)
            pBest_pos[improved] = positions[improved]

            gen_best_idx = np.argmax(fitness_scores)
            if fitness_scores[gen_best_idx] > gBest_fit:
                gBest_fit = fitness_scores[gen_best_idx]
                gBest_pos = positions[gen_best_idx].copy()

            fitness_history.append(gBest_fit)
            accuracy_history.append(float(accuracies[gen_best_idx]))

            r1 = self.rng.random((self.pop_size, n_features))
            r2 = self.rng.random((self.pop_size, n_features))

            velocities = (
                self.w * velocities
                + self.c1 * r1 * (pBest_pos - positions)
                + self.c2 * r2 * (gBest_pos - positions)
            )

            prob = _sigmoid(velocities)
            positions = (self.rng.random((self.pop_size, n_features)) < prob).astype(float)

        return fitness_history, accuracy_history, gBest_pos, gBest_fit

    # ── Public interface ──────────────────────────────────────

    def run(self, X: np.ndarray, y: np.ndarray) -> dict:
        n_features = X.shape[1]
        n_ga = max(1, int(self.n_generations * self.ga_ratio))
        n_pso = max(1, self.n_generations - n_ga)

        # Seed population
        population = _random_population(self.pop_size, n_features, self.rng)

        # ── Phase 1: GA exploration ───────────────────────────
        population, ga_fit_hist, ga_acc_hist, ga_best, ga_best_fit = (
            self._ga_phase(population, X, y, n_ga)
        )

        # ── Phase 2: PSO exploitation ─────────────────────────
        pso_fit_hist, pso_acc_hist, pso_best, pso_best_fit = (
            self._pso_phase(population, X, y, n_pso, ga_best, ga_best_fit)
        )

        # Stitch histories
        fitness_history = ga_fit_hist + pso_fit_hist
        accuracy_history = ga_acc_hist + pso_acc_hist
        best_chromosome = pso_best
        best_fitness = pso_best_fit

        return {
            "best_chromosome": best_chromosome,
            "best_fitness": best_fitness,
            "best_accuracy": float(np.max(accuracy_history)),
            "fitness_history": fitness_history,
            "accuracy_history": accuracy_history,
            "ga_generations": n_ga,    # where GA→PSO transition happened
            "method": "Hybrid GA-PSO",
        }

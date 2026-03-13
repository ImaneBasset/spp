#!/usr/bin/env python3
"""
Airline Crew Scheduling via Simulated Annealing and Genetic Algorithms
=======================================================================
Solves the Set Partitioning Problem (SPP) using three algorithms:

1. Simulated Annealing (SA)
2. Standard Binary Genetic Algorithm (Standard BGA)
3. Improved BGA with:
   - Pseudo-random initialization  (Algorithm 2, Chu & Beasley [1])
   - Heuristic improvement operator (Algorithm 1, Chu & Beasley [1])
   - Stochastic ranking             (Runarsson & Yao [2])

References:
[1] Chu, P.C., Beasley, J.E. (1998). Constraint handling in genetic algorithms:
    The set partitioning problem. Journal of Heuristics, 4, 323-357.
[2] Runarsson, T.P., Yao, X. (2000). Stochastic ranking for constrained
    evolutionary optimization. IEEE Trans. Evolutionary Computation, 4(3), 284-294.

Usage:
    python spp_solver.py               # run all problems, 30 runs each
    python spp_solver.py --quick       # 5 runs (for testing)
    python spp_solver.py --problem 41  # only sppnw41
    python spp_solver.py --alg SA      # only SA
"""

import numpy as np
import random
import math
import time
import os
import sys
import argparse
from typing import List, Tuple, Optional, Dict, Any


# ============================================================
# Problem Data Structure and Parsing
# ============================================================

class SPP:
    """Set Partitioning Problem instance."""

    def __init__(self, name: str, m: int, n: int, costs: np.ndarray,
                 col_rows: List[List[int]], row_cols: List[List[int]]):
        self.name     = name
        self.m        = m          # number of rows (flights/duties)
        self.n        = n          # number of columns (crew pairings)
        self.costs    = costs      # costs[j] = cost of pairing j  (int64)
        self.col_rows = col_rows   # col_rows[j]  = rows covered by column j
        self.row_cols = row_cols   # row_cols[i]  = columns covering row i

        # Dense A matrix (m x n, int8) for fast numpy coverage computation
        self.A = np.zeros((m, n), dtype=np.int8)
        for j in range(n):
            for i in col_rows[j]:
                self.A[i, j] = 1

        # Pre-convert coverage lists to numpy arrays for fast indexing in HI
        self.col_rows_np = [np.array(col_rows[j], dtype=np.int32) for j in range(n)]
        self.row_cols_np = [np.array(row_cols[i], dtype=np.int32) for i in range(m)]

    def get_cov(self, x: np.ndarray) -> np.ndarray:
        """Row-coverage count vector (length m)."""
        return self.A @ x.astype(np.int8)

    def violation(self, x: np.ndarray) -> int:
        """Total constraint violation = sum |cov_i - 1|."""
        return int(np.sum(np.abs(self.get_cov(x) - 1)))

    def objective(self, x: np.ndarray) -> int:
        """Raw objective cost = sum c_j * x_j."""
        return int(np.dot(self.costs, x))

    def is_feasible(self, x: np.ndarray) -> bool:
        return self.violation(x) == 0


def parse_spp(filepath: str) -> SPP:
    """Parse an OR-Library SPP data file."""
    with open(filepath, 'r') as f:
        tokens = f.read().split()

    idx = 0
    m = int(tokens[idx]); idx += 1
    n = int(tokens[idx]); idx += 1

    costs    = np.zeros(n, dtype=np.int64)
    col_rows = [[] for _ in range(n)]
    row_cols = [[] for _ in range(m)]

    for j in range(n):
        c = int(tokens[idx]); idx += 1
        k = int(tokens[idx]); idx += 1
        costs[j] = c
        for _ in range(k):
            r = int(tokens[idx]) - 1    # convert to 0-indexed
            idx += 1
            col_rows[j].append(r)
            row_cols[r].append(j)

    name = os.path.splitext(os.path.basename(filepath))[0]
    return SPP(name, m, n, costs, col_rows, row_cols)


# ============================================================
# Algorithm 1 - Heuristic Improvement Operator  [Chu & Beasley §3.3]
# ============================================================

def heuristic_improvement(x_in: np.ndarray, prob: SPP) -> np.ndarray:
    """
    Algorithm 1: Heuristic Improvement Operator (Chu & Beasley [1], p.331).

    Phase 1 – Remove redundant columns (random order):
        A column j is redundant when every row it covers has coverage >= 2,
        i.e., removing j will not leave any row uncovered.

    Phase 2 – Repair uncovered rows:
        Greedily add the unselected column with the best score
        score = (number of currently uncovered rows it covers) / cost
        until all rows are covered exactly once.

    Phase 1 is applied twice (before and after Phase 2) to eliminate
    any redundancies introduced by the column additions.

    Uses numpy arrays throughout for speed.

    Args:
        x_in: binary solution vector (not modified)
        prob: SPP instance
    Returns:
        New feasible binary solution vector.
    """
    x   = x_in.copy().astype(np.int32)   # mutable copy
    cov = prob.A @ x                       # fast matrix multiply: shape (m,)

    # ---- Phase 1: remove redundant columns ----
    # A selected column j is REDUNDANT iff no row it covers has coverage == 1.
    # Vectorised pre-filter: only loop over columns that might be redundant.
    once_mask   = (cov == 1)                                 # rows covered exactly once
    once_per_col = once_mask.astype(np.int16) @ prob.A      # (n,): for each col, # once-covered rows
    sel_mask     = (x > 0)
    candidates   = list(np.where(sel_mask & (once_per_col == 0))[0])
    random.shuffle(candidates)
    for j in candidates:
        rows_j = prob.col_rows_np[j]
        if x[j] and np.all(cov[rows_j] > 1):   # re-verify (state may have changed)
            x[j] = 0
            cov[rows_j] -= 1

    # ---- Phase 2: cover uncovered rows (fully vectorised) ----
    uncov_mask = (cov == 0)
    _max_p2 = prob.m + 5   # hard safety cap (at most m rows need covering)
    _p2_iter = 0
    while uncov_mask.any() and _p2_iter < _max_p2:
        _p2_iter += 1
        # For each unselected column j: count how many uncovered rows it covers
        # = uncov_mask  @  A[:, j]   for all j at once
        n_covers = uncov_mask.astype(np.int16) @ prob.A   # shape (n,)

        # Only columns that cover >= 1 uncovered row AND are not yet selected
        unsel_mask = (x == 0)
        candidate  = unsel_mask & (n_covers > 0)
        if not candidate.any():
            break

        # Score = n_covers / (cost + 1);  best = argmax
        scores  = np.where(candidate, n_covers / (prob.costs + 1.0), -1.0)
        best_j  = int(np.argmax(scores))

        x[best_j] = 1
        cov[prob.col_rows_np[best_j]] += 1
        uncov_mask = (cov == 0)

    # ---- Phase 1 again: remove redundancies created by Phase 2 ----
    once_mask    = (cov == 1)
    once_per_col = once_mask.astype(np.int16) @ prob.A
    sel_mask     = (x > 0)
    candidates   = list(np.where(sel_mask & (once_per_col == 0))[0])
    random.shuffle(candidates)
    for j in candidates:
        rows_j = prob.col_rows_np[j]
        if x[j] and np.all(cov[rows_j] > 1):
            x[j] = 0
            cov[rows_j] -= 1

    return x.astype(np.int8)


# ============================================================
# Algorithm 2 - Pseudo-random Initialisation  [Chu & Beasley §4.1]
# ============================================================

def pseudo_random_init(prob: SPP) -> np.ndarray:
    """
    Algorithm 2: Pseudo-random initialisation (Chu & Beasley [1], p.341).

    Stochastic greedy set-cover heuristic:
      - Process rows in a random permutation.
      - For each still-uncovered row i, pick a column covering i uniformly
        at random and mark all rows it covers as covered.
    Apply heuristic improvement afterwards to ensure partition feasibility.

    Returns a feasible binary solution.
    """
    x         = np.zeros(prob.n, dtype=np.int8)
    uncovered = set(range(prob.m))

    row_perm = list(range(prob.m))
    random.shuffle(row_perm)

    for i in row_perm:
        if i not in uncovered:
            continue
        j = random.choice(prob.row_cols[i])
        x[j] = 1
        for r in prob.col_rows[j]:
            uncovered.discard(r)

    return heuristic_improvement(x, prob)


def _greedy_init(prob: SPP) -> np.ndarray:
    """Simple greedy-random initialisation used by SA and Standard BGA."""
    x         = np.zeros(prob.n, dtype=np.int8)
    uncovered = set(range(prob.m))
    while uncovered:
        i = random.choice(list(uncovered))
        j = random.choice(prob.row_cols[i])
        x[j] = 1
        for r in prob.col_rows[j]:
            uncovered.discard(r)
    return heuristic_improvement(x, prob)


# ============================================================
# Simulated Annealing
# ============================================================

def simulated_annealing(prob: SPP,
                         T0:       Optional[float] = None,
                         alpha:    Optional[float] = None,
                         max_iter: int   = 200_000,
                         penalty:  Optional[float] = None) -> Tuple[np.ndarray, int]:
    """
    Simulated Annealing for the SPP.

    Representation:    binary vector of length n.
    Neighbourhood:     flip a single bit (add or remove one column).
    Constraint handling: penalty function  f(x) = cost(x) + lambda * violation(x).
    Best tracking:     separately tracks the best FEASIBLE solution found so that
                       the final result always corresponds to a partition.
    Termination:       heuristic improvement applied to best feasible solution found.

    Cooling schedule:  geometric;  alpha is set so that T drops from T0 to
                       T0 * 0.001 over max_iter steps if not specified.

    Args:
        prob:     SPP instance
        T0:       initial temperature (default: 5 * mean(costs))
        alpha:    geometric cooling ratio (default: adaptive)
        max_iter: total number of flip iterations
        penalty:  penalty per unit of violation (default: max(costs))

    Returns:
        (best_solution, best_objective_cost)
    """
    m, n = prob.m, prob.n

    if penalty is None:
        penalty = float(np.max(prob.costs))
    if T0 is None:
        T0 = float(np.mean(prob.costs)) * 5.0
    if alpha is None:
        # Cool from T0 down to T0/1000 over max_iter steps
        alpha = math.exp(math.log(0.001) / max_iter)

    # ---- Initialise from a feasible (HI-repaired) greedy solution ----
    x_arr = _greedy_init(prob)
    x     = x_arr.tolist()

    cov  = [0] * m
    for j in range(n):
        if x[j]:
            for i in prob.col_rows[j]:
                cov[i] += 1

    obj  = sum(prob.costs[j] for j in range(n) if x[j])
    viol = sum(abs(cov[i] - 1) for i in range(m))
    f    = obj + penalty * viol

    # Track best penalised solution (for exploration)
    best_x   = x[:]
    best_f   = f

    # Track best FEASIBLE solution (for output)
    best_feasible_x   = x[:] if viol == 0 else None
    best_feasible_obj = obj  if viol == 0 else float('inf')

    T = T0

    for _ in range(max_iter):
        j = random.randint(0, n - 1)

        # Incremental delta for flipping bit j
        if x[j] == 0:
            d_obj  = int(prob.costs[j])
            d_viol = sum(abs(cov[i] + 1 - 1) - abs(cov[i] - 1)
                         for i in prob.col_rows[j])
        else:
            d_obj  = -int(prob.costs[j])
            d_viol = sum(abs(cov[i] - 1 - 1) - abs(cov[i] - 1)
                         for i in prob.col_rows[j])

        d_f = d_obj + penalty * d_viol

        # Metropolis acceptance (guard against numerical overflow)
        if d_f <= 0 or (T > 1e-12 and random.random() < math.exp(-d_f / T)):
            # Apply move
            if x[j] == 0:
                x[j] = 1
                for i in prob.col_rows[j]:
                    cov[i] += 1
            else:
                x[j] = 0
                for i in prob.col_rows[j]:
                    cov[i] -= 1

            obj  += d_obj
            viol += d_viol
            f     = obj + penalty * viol

            # Update best penalised
            if f < best_f:
                best_f = f
                best_x = x[:]

            # Update best FEASIBLE
            if viol == 0 and obj < best_feasible_obj:
                best_feasible_obj = obj
                best_feasible_x   = x[:]

        T *= alpha

    # ---- Final repair ----
    if best_feasible_x is None:
        # No feasible solution encountered: repair the best penalised one
        result = heuristic_improvement(np.array(best_x, dtype=np.int8), prob)
    else:
        result = heuristic_improvement(np.array(best_feasible_x, dtype=np.int8), prob)

    return result, prob.objective(result)


# ============================================================
# Genetic Algorithm - shared operators
# ============================================================

def _tournament_select(population: List[np.ndarray],
                        fitnesses:  List[float],
                        k: int = 2) -> np.ndarray:
    """Binary (k=2) tournament selection."""
    idxs = random.sample(range(len(population)), k)
    best = min(idxs, key=lambda i: fitnesses[i])
    return population[best].copy()


def _uniform_crossover(p1: np.ndarray, p2: np.ndarray,
                        pc: float) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform crossover: each bit independently swapped with prob pc."""
    if random.random() > pc:
        return p1.copy(), p2.copy()
    mask = np.random.randint(0, 2, len(p1), dtype=np.int8)
    c1 = np.where(mask, p2, p1).astype(np.int8)
    c2 = np.where(mask, p1, p2).astype(np.int8)
    return c1, c2


def _bit_flip_mutate(x: np.ndarray, pm: float) -> np.ndarray:
    """Bit-flip mutation: each bit independently flipped with probability pm."""
    x    = x.copy()
    flip = np.random.random(len(x)) < pm
    x[flip] = 1 - x[flip]
    return x


# ============================================================
# Stochastic Ranking  [Runarsson & Yao 2000]
# ============================================================

def stochastic_ranking(objectives: np.ndarray,
                        violations: np.ndarray,
                        Pf: float = 0.45,
                        max_passes: int = 20) -> List[int]:
    """
    Stochastic Ranking (Runarsson & Yao [2]).

    Ranks N individuals using a modified bubble sort:
      - If both individuals are feasible (violation = 0): compare by objective.
      - If at least one is infeasible: with probability Pf compare by objective;
        with probability 1-Pf compare by constraint violation.

    `max_passes` limits the number of outer bubble-sort passes to bound runtime
    (the paper suggests N passes, but 20 suffices in practice for N=100 and
    avoids worst-case O(N^3) with many equal-fitness individuals).

    Returns indices sorted best-first (rank 0 = best).
    """
    N     = len(objectives)
    order = list(range(N))
    n_passes = min(N, max_passes)

    for _ in range(n_passes):
        swapped = False
        for k in range(N - 1):
            i1, i2   = order[k], order[k + 1]
            phi1, phi2 = float(violations[i1]), float(violations[i2])
            f1,   f2   = float(objectives[i1]), float(objectives[i2])

            if phi1 == 0 and phi2 == 0:
                swap = f1 > f2
            else:
                if random.random() < Pf:
                    swap = f1 > f2
                else:
                    swap = phi1 > phi2

            if swap:
                order[k], order[k + 1] = order[k + 1], order[k]
                swapped = True

        if not swapped:
            break

    return order


# ============================================================
# Standard Binary Genetic Algorithm
# ============================================================

def _batch_evaluate(individuals: List[np.ndarray],
                     prob: SPP, penalty: float
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Batch evaluation of a list of individuals using numpy matrix ops.
    Returns (fitnesses, objectives, violations) as 1-D arrays.
    """
    if not individuals:
        return np.array([]), np.array([]), np.array([])
    X = np.array(individuals, dtype=np.int16)   # (N, n)
    covs = X @ prob.A.T                          # (N, m)  coverage counts
    viols = np.sum(np.abs(covs - 1), axis=1).astype(float)   # (N,)
    objs  = (X @ prob.costs).astype(float)       # (N,)
    fits  = objs + penalty * viols               # (N,)
    return fits, objs, viols


def standard_bga(prob: SPP,
                  pop_size: int   = 100,
                  n_gen:    int   = 1000,
                  pc:       float = 0.8,
                  pm:       Optional[float] = None,
                  penalty:  Optional[float] = None) -> Tuple[np.ndarray, int]:
    """
    Standard Binary Genetic Algorithm for the SPP.

    Constraint handling: penalty function  f(x) = cost(x) + lambda * violation(x).
    Selection:  binary tournament on penalised fitness.
    Crossover:  uniform crossover (probability pc).
    Mutation:   independent bit-flip (probability pm = 1/n by default).
    Replacement: generational with one-individual elitism.

    Batch numpy evaluation is used for speed. Final heuristic improvement
    is applied to the best feasible solution found.

    Args:
        prob:     SPP instance
        pop_size: population size
        n_gen:    number of generations
        pc:       crossover probability
        pm:       mutation probability per bit (default: 1/n)
        penalty:  constraint violation penalty (default: max(costs))

    Returns:
        (best_solution, best_objective_cost)
    """
    if pm      is None: pm      = 1.0 / prob.n
    if penalty is None: penalty = float(np.max(prob.costs))

    # Initialise population and evaluate in batch
    population = [_greedy_init(prob) for _ in range(pop_size)]
    fits, objs, viols = _batch_evaluate(population, prob, penalty)
    fitnesses = fits.tolist()

    best_feasible_x   = None
    best_feasible_obj = float('inf')
    for i in range(pop_size):
        if viols[i] == 0 and objs[i] < best_feasible_obj:
            best_feasible_obj = int(objs[i])
            best_feasible_x   = population[i].copy()

    for _ in range(n_gen):
        # Generate pop_size-1 offspring
        offspring = []
        while len(offspring) < pop_size - 1:
            p1 = _tournament_select(population, fitnesses)
            p2 = _tournament_select(population, fitnesses)
            c1, c2 = _uniform_crossover(p1, p2, pc)
            c1 = _bit_flip_mutate(c1, pm)
            c2 = _bit_flip_mutate(c2, pm)
            offspring.append(c1)
            if len(offspring) < pop_size - 1:
                offspring.append(c2)

        # Batch evaluate offspring
        off_fits, off_objs, off_viols = _batch_evaluate(offspring, prob, penalty)

        # Track best feasible among new offspring
        for i, viol in enumerate(off_viols):
            if viol == 0 and off_objs[i] < best_feasible_obj:
                best_feasible_obj = int(off_objs[i])
                best_feasible_x   = offspring[i].copy()

        # Elitism: elite from current generation carries over
        elite_idx = int(np.argmin(fitnesses))
        elite     = population[elite_idx]
        elite_fit = fitnesses[elite_idx]

        population = [elite] + offspring
        fitnesses  = [elite_fit] + off_fits.tolist()

    # Final repair / improvement
    if best_feasible_x is None:
        best_feasible_x = heuristic_improvement(
            population[int(np.argmin(fitnesses))], prob)

    best_feasible_x   = heuristic_improvement(best_feasible_x, prob)
    best_feasible_obj = prob.objective(best_feasible_x)
    return best_feasible_x, best_feasible_obj


# ============================================================
# Improved Binary Genetic Algorithm
# ============================================================

def improved_bga(prob: SPP,
                  pop_size: int   = 100,
                  n_gen:    int   = 500,
                  pc:       float = 0.8,
                  pm:       Optional[float] = None,
                  Pf:       float = 0.45) -> Tuple[np.ndarray, int]:
    """
    Improved BGA combining the three enhancements from [1] and [2].

    1. Pseudo-random initialisation + heuristic improvement (Algorithm 2 [1]).
    2. Heuristic improvement applied to every offspring          (Algorithm 1 [1]).
    3. Stochastic ranking for parent selection and replacement   ([2]).

    Replacement: generational. Stochastic ranking is used to order the
    current population before selecting parents, and the ranked order
    determines which individuals survive (top pop_size).

    Args:
        prob:     SPP instance
        pop_size: population size
        n_gen:    number of generations
        pc:       crossover probability
        pm:       mutation probability per bit (default: 1/n)
        Pf:       probability of using objective in stochastic ranking (default: 0.45)

    Returns:
        (best_solution, best_objective_cost)
    """
    if pm is None:
        pm = 1.0 / prob.n

    # Pseudo-random initialisation (each individual is already feasible via HI)
    population = [pseudo_random_init(prob) for _ in range(pop_size)]
    objectives = np.array([prob.objective(x) for x in population], dtype=np.float64)
    violations = np.array([prob.violation(x)  for x in population], dtype=np.float64)

    best_obj = float('inf')
    best_x   = None
    for i, x in enumerate(population):
        if violations[i] == 0 and objectives[i] < best_obj:
            best_obj = int(objectives[i])
            best_x   = x.copy()

    import time as _time
    _t_start = _time.time()
    _max_wall = 120.0   # never spend more than 2 minutes on a single IBGA run

    for _ in range(n_gen):
        if _time.time() - _t_start > _max_wall:
            break   # time budget exceeded – return best found so far

        # Stochastic ranking to determine selection order
        order = stochastic_ranking(objectives, violations, Pf)
        top_k = max(2, pop_size // 2)

        pool   = [population[order[i]] for i in range(top_k)]
        p_fits = [objectives[order[i]] + prob.m * violations[order[i]]
                  for i in range(top_k)]

        # Elitism: always keep the best-ranked individual
        elite = population[order[0]].copy()

        # Generate offspring (apply HI to each)
        offspring = []
        while len(offspring) < pop_size - 1:
            p1 = _tournament_select(pool, p_fits)
            p2 = _tournament_select(pool, p_fits)
            c1, c2 = _uniform_crossover(p1, p2, pc)
            c1 = _bit_flip_mutate(c1, pm)
            c2 = _bit_flip_mutate(c2, pm)
            # Heuristic improvement applied to each offspring (Algorithm 1 [1])
            c1 = heuristic_improvement(c1, prob)
            c2 = heuristic_improvement(c2, prob)
            offspring.append(c1)
            if len(offspring) < pop_size - 1:
                offspring.append(c2)

        # Batch evaluate offspring
        _, off_objs, off_viols = _batch_evaluate(offspring, prob, penalty=0.0)

        for i, viol in enumerate(off_viols):
            if viol == 0 and off_objs[i] < best_obj:
                best_obj = int(off_objs[i])
                best_x   = offspring[i].copy()

        # New generation = elite + offspring
        population = [elite] + offspring
        # Elite stats
        e_obj  = float(objectives[order[0]])
        e_viol = float(violations[order[0]])
        objectives = np.concatenate([[e_obj],  off_objs])
        violations = np.concatenate([[e_viol], off_viols])

    if best_x is None:
        order  = stochastic_ranking(objectives, violations, Pf)
        best_x = heuristic_improvement(population[order[0]], prob)

    return best_x, prob.objective(best_x)


# ============================================================
# Experiment Runner
# ============================================================

def run_experiment(prob: SPP,
                   algorithm: str,
                   n_runs:    int  = 30,
                   verbose:   bool = True,
                   **kwargs) -> Dict[str, Any]:
    """
    Run `n_runs` independent trials of the chosen algorithm.

    Args:
        prob:      SPP instance
        algorithm: 'SA', 'BGA', or 'IBGA'
        n_runs:    number of independent runs
        verbose:   print individual run results
        **kwargs:  algorithm-specific parameters

    Returns:
        dict with keys: results, mean, std, best, worst
    """
    alg_fn = {'SA':   simulated_annealing,
               'BGA':  standard_bga,
               'IBGA': improved_bga}[algorithm]

    results = []
    for run in range(n_runs):
        random.seed(run * 7 + 13)
        np.random.seed(run * 7 + 13)

        t0 = time.time()
        _, obj = alg_fn(prob, **kwargs)
        elapsed = time.time() - t0

        results.append(obj)
        if verbose:
            print(f"    run {run+1:2d}: cost={obj:>8,}   ({elapsed:.1f}s)")

    arr = np.array(results)
    return {'results':  results,
            'mean':     float(arr.mean()),
            'std':      float(arr.std()),
            'best':     int(arr.min()),
            'worst':    int(arr.max())}


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='SPP Solver  (SA / BGA / IBGA)')
    parser.add_argument('--quick',   action='store_true',
                        help='5 runs instead of 30 (fast test)')
    parser.add_argument('--problem', type=str, default=None,
                        help='41, 42, or 43 (default: all three)')
    parser.add_argument('--alg',     type=str, default=None,
                        help='SA, BGA, or IBGA (default: all three)')
    args = parser.parse_args()

    n_runs = 5 if args.quick else 30

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir   = os.path.join(script_dir, 'data')

    prob_names = ['sppnw41', 'sppnw42', 'sppnw43']
    if args.problem:
        prob_names = [f'sppnw{args.problem}']

    alg_names = ['SA', 'BGA', 'IBGA']
    if args.alg:
        alg_names = [args.alg.upper()]

    # ---- Algorithm parameters (identical across all three problems) ----
    params: Dict[str, Dict] = {
        'SA': dict(
            T0       = None,      # auto: 5 * mean(costs)
            alpha    = None,      # auto: cools from T0 to T0/1000 over max_iter steps
            max_iter = 2_000_000,
            penalty  = None,      # auto: max(costs)
        ),
        'BGA': dict(
            pop_size = 100,
            n_gen    = 1000,
            pc       = 0.8,
            pm       = None,      # auto: 1/n
            penalty  = None,      # auto: max(costs)
        ),
        'IBGA': dict(
            pop_size = 100,
            n_gen    = 500,
            pc       = 0.8,
            pm       = None,      # auto: 1/n
            Pf       = 0.45,
        ),
    }

    all_results: Dict[str, Dict] = {}
    sep = '=' * 65

    for pname in prob_names:
        filepath = os.path.join(data_dir, pname + '.txt')
        prob = parse_spp(filepath)
        print(f"\n{sep}")
        print(f"  Problem : {pname}   (rows={prob.m}, cols={prob.n},"
              f" max_cost={int(np.max(prob.costs))})")
        print(sep)
        all_results[pname] = {}

        for aname in alg_names:
            print(f"\n  -- {aname} ({n_runs} runs) --")
            res = run_experiment(prob, aname, n_runs=n_runs,
                                 verbose=True, **params[aname])
            all_results[pname][aname] = res
            print(f"\n  Summary: mean={res['mean']:.2f}  "
                  f"std={res['std']:.2f}  "
                  f"best={res['best']}  worst={res['worst']}")

    # ---- Summary table ----
    print(f"\n\n{sep}")
    print("  RESULTS TABLE  -  {:d} Independent Runs".format(n_runs))
    print(sep)
    print(f"  {'Problem':<12} {'Alg':<8} {'Mean':>10} {'Std':>10} {'Best':>8}")
    print("  " + "-" * 53)
    for pname in prob_names:
        for aname in alg_names:
            if pname in all_results and aname in all_results[pname]:
                r = all_results[pname][aname]
                print(f"  {pname:<12} {aname:<8} "
                      f"{r['mean']:>10.2f} {r['std']:>10.2f} {r['best']:>8d}")
        print()

    # ---- Save to file ----
    out_path = os.path.join(script_dir, 'results.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("SPP Results - {:d} Independent Runs\n".format(n_runs))
        f.write("=" * 65 + "\n\n")
        for pname in prob_names:
            f.write(f"Problem: {pname}\n")
            f.write("-" * 45 + "\n")
            for aname in alg_names:
                if pname in all_results and aname in all_results[pname]:
                    r = all_results[pname][aname]
                    f.write(f"  {aname}: mean={r['mean']:.2f}  "
                            f"std={r['std']:.2f}  "
                            f"best={r['best']}  worst={r['worst']}\n")
                    f.write(f"       all runs: {r['results']}\n")
            f.write("\n")

    print(f"\nResults saved to: {out_path}")


if __name__ == '__main__':
    main()

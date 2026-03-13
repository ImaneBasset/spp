#!/usr/bin/env python3
"""
spp_common.py
=============
Shared data structures, parsing, and utilities used by all three SPP solvers.

Contents
--------
  SPP           – problem data class
  parse_spp     – OR-Library file parser
  heuristic_improvement  – Algorithm 1 (Chu & Beasley [1])
  pseudo_random_init     – Algorithm 2 (Chu & Beasley [1])
  _greedy_init           – plain greedy initialisation (SA / BGA)
  stochastic_ranking     – Runarsson & Yao [2]
  _tournament_select     – binary tournament
  _uniform_crossover     – uniform crossover
  _bit_flip_mutate       – bit-flip mutation
  _batch_evaluate        – vectorised population evaluation
  run_experiment         – generic multi-run driver

References
----------
[1] Chu, P.C., Beasley, J.E. (1998). Constraint handling in genetic algorithms:
    The set partitioning problem. Journal of Heuristics, 4, 323-357.
[2] Runarsson, T.P., Yao, X. (2000). Stochastic ranking for constrained
    evolutionary optimization. IEEE Trans. Evolutionary Computation, 4(3), 284-294.
"""

import numpy as np
import random
import time
import os
from typing import Callable, Dict, Any, List, Tuple, Optional


# ============================================================
# Problem Data Structure
# ============================================================

class SPP:
    """Set Partitioning Problem instance."""

    def __init__(self, name: str, m: int, n: int, costs: np.ndarray,
                 col_rows: List[List[int]], row_cols: List[List[int]]):
        self.name     = name
        self.m        = m          # number of rows (flights / duties)
        self.n        = n          # number of columns (crew pairings)
        self.costs    = costs      # costs[j] = cost of pairing j  (int64)
        self.col_rows = col_rows   # col_rows[j] = rows covered by column j
        self.row_cols = row_cols   # row_cols[i] = columns covering row i

        # Dense A matrix (m × n, int8) for fast numpy coverage computation
        self.A = np.zeros((m, n), dtype=np.int8)
        for j in range(n):
            for i in col_rows[j]:
                self.A[i, j] = 1

        # Numpy-array versions of adjacency lists (faster indexing in HI)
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


# ============================================================
# Parser
# ============================================================

def parse_spp(filepath: str) -> SPP:
    """
    Parse an OR-Library SPP data file.

    File format (sppinfo.html):
        Line 1: m  n
        For each column j (j = 1 … n):
            cost(j)  k(j)  row_1 row_2 … row_k(j)
    """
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
# Algorithm 1 – Heuristic Improvement Operator  [Chu & Beasley §3.3]
# ============================================================

def heuristic_improvement(x_in: np.ndarray, prob: SPP) -> np.ndarray:
    """
    Algorithm 1: Heuristic Improvement Operator (Chu & Beasley [1], p.331).

    Phase 1 – Remove redundant columns (random order):
        A column j is redundant when every row it covers has coverage >= 2,
        i.e., removing j leaves no row uncovered.

    Phase 2 – Repair uncovered rows:
        Greedily add the unselected column with the best score
            score = (# currently uncovered rows it covers) / cost
        until all rows are covered.

    Phase 1 is run both before and after Phase 2 to eliminate any
    redundancy introduced by the greedy additions.

    Args:
        x_in : binary solution vector (not modified in place)
        prob  : SPP instance
    Returns:
        New feasible binary solution vector (np.int8).
    """
    x   = x_in.copy().astype(np.int32)
    cov = prob.A @ x                        # coverage counts, shape (m,)

    # ---- Phase 1: remove redundant columns ----
    once_mask    = (cov == 1)
    once_per_col = once_mask.astype(np.int16) @ prob.A   # (n,)
    candidates   = list(np.where((x > 0) & (once_per_col == 0))[0])
    random.shuffle(candidates)
    for j in candidates:
        rows_j = prob.col_rows_np[j]
        if x[j] and np.all(cov[rows_j] > 1):
            x[j] = 0
            cov[rows_j] -= 1

    # ---- Phase 2: repair uncovered rows ----
    uncov = (cov == 0)
    _max_p2 = prob.m + 5   # hard safety cap (at most m rows need covering)
    _p2_iter = 0
    while uncov.any() and _p2_iter < _max_p2:
        _p2_iter += 1
        n_covers  = uncov.astype(np.int16) @ prob.A   # (n,)
        candidate = (x == 0) & (n_covers > 0)
        if not candidate.any():
            break
        scores = np.where(candidate, n_covers / (prob.costs + 1.0), -1.0)
        best_j = int(np.argmax(scores))
        x[best_j] = 1
        cov[prob.col_rows_np[best_j]] += 1
        uncov = (cov == 0)

    # ---- Phase 1 again: remove redundancies created by Phase 2 ----
    once_mask    = (cov == 1)
    once_per_col = once_mask.astype(np.int16) @ prob.A
    candidates   = list(np.where((x > 0) & (once_per_col == 0))[0])
    random.shuffle(candidates)
    for j in candidates:
        rows_j = prob.col_rows_np[j]
        if x[j] and np.all(cov[rows_j] > 1):
            x[j] = 0
            cov[rows_j] -= 1

    return x.astype(np.int8)


# ============================================================
# Algorithm 2 – Pseudo-random Initialisation  [Chu & Beasley §4.1]
# ============================================================

def pseudo_random_init(prob: SPP) -> np.ndarray:
    """
    Algorithm 2: Pseudo-random initialisation (Chu & Beasley [1], p.341).

    Stochastic greedy set-cover:
      - Shuffle all rows.
      - For each still-uncovered row i, pick a column covering i at random
        and mark all rows it covers as covered.
    Apply heuristic improvement to guarantee partition feasibility.

    Returns a feasible binary solution (np.int8).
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
    """
    Simple greedy-random initialisation used by SA and Standard BGA.

    Repeatedly picks a random uncovered row, then a random column that
    covers it, until all rows are covered.  HI is applied to produce
    a partition (no over-coverage).
    """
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
# Stochastic Ranking  [Runarsson & Yao 2000]
# ============================================================

def stochastic_ranking(objectives: np.ndarray,
                        violations: np.ndarray,
                        Pf: float = 0.45,
                        max_passes: int = 20) -> List[int]:
    """
    Stochastic Ranking (Runarsson & Yao [2]).

    Modified bubble sort over N individuals:
      - Both feasible  → compare by objective value.
      - At least one infeasible:
            with prob Pf  → compare by objective
            with prob 1-Pf → compare by violation

    max_passes caps the outer loop to avoid O(N^3) worst-case cost
    when many individuals have identical fitness values.

    Returns a list of indices sorted best-first (index 0 = best).
    """
    N        = len(objectives)
    order    = list(range(N))
    n_passes = min(N, max_passes)

    for _ in range(n_passes):
        swapped = False
        for k in range(N - 1):
            i1, i2     = order[k], order[k + 1]
            phi1, phi2 = float(violations[i1]), float(violations[i2])
            f1,   f2   = float(objectives[i1]), float(objectives[i2])

            if phi1 == 0 and phi2 == 0:
                swap = f1 > f2
            else:
                swap = (f1 > f2) if random.random() < Pf else (phi1 > phi2)

            if swap:
                order[k], order[k + 1] = order[k + 1], order[k]
                swapped = True

        if not swapped:
            break

    return order


# ============================================================
# GA Operators (shared by BGA and IBGA)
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
    """Uniform crossover: each bit independently swapped with probability pc."""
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


def _batch_evaluate(individuals: List[np.ndarray],
                     prob: SPP, penalty: float
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorised evaluation of a whole population in one pass.

    Returns
    -------
    fitnesses  : penalised fitness  f = obj + penalty * viol   (N,)
    objectives : raw cost           sum c_j x_j                (N,)
    violations : constraint viol   sum |cov_i - 1|             (N,)
    """
    if not individuals:
        return np.array([]), np.array([]), np.array([])
    X     = np.array(individuals, dtype=np.int16)        # (N, n)
    covs  = X @ prob.A.T                                  # (N, m)
    viols = np.sum(np.abs(covs - 1), axis=1).astype(float)
    objs  = (X @ prob.costs).astype(float)
    fits  = objs + penalty * viols
    return fits, objs, viols


# ============================================================
# Generic Multi-run Experiment Driver
# ============================================================

def run_experiment(prob: SPP,
                   alg_fn: Callable,
                   n_runs: int  = 30,
                   verbose: bool = True,
                   **kwargs) -> Dict[str, Any]:
    """
    Run `n_runs` independent trials of `alg_fn(prob, **kwargs)`.

    Each run uses a deterministic seed (run * 7 + 13) for reproducibility.

    Returns
    -------
    dict with keys: results (list), mean, std, best, worst
    """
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
    return {
        'results': results,
        'mean':    float(arr.mean()),
        'std':     float(arr.std()),
        'best':    int(arr.min()),
        'worst':   int(arr.max()),
    }


# ============================================================
# Data directory helper
# ============================================================

def default_data_dir() -> str:
    """Return the 'data' folder next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def load_problem(number: str, data_dir: Optional[str] = None) -> SPP:
    """Load sppnw<number>.txt from data_dir (default: ./data/)."""
    if data_dir is None:
        data_dir = default_data_dir()
    return parse_spp(os.path.join(data_dir, f'sppnw{number}.txt'))

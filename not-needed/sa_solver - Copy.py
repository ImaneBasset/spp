#!/usr/bin/env python3
"""
sa_solver.py  –  Simulated Annealing for the Airline Crew Scheduling (SPP)
===========================================================================

To run:  python sa_solver.py

To change what is solved or how the algorithm behaves, edit the two
sections marked  USER SETTINGS  and  PARAMETERS  below.

References
----------
[1] Chu, P.C., Beasley, J.E. (1998). Constraint handling in genetic
    algorithms: The set partitioning problem. J. Heuristics, 4, 323-357.
"""

import math
import random
import time
import os

import numpy as np


# ============================================================
# USER SETTINGS  –  edit these to change what gets solved
# ============================================================

# Which problem files to solve (must be in the data/ subfolder)
PROBLEM_FILES = [
    'data/sppnw41.txt',
    'data/sppnw42.txt',
    'data/sppnw43.txt',
]

# How many independent runs to perform per problem
N_RUNS = 30


# ============================================================
# PARAMETERS  –  edit these to tune the algorithm
# ============================================================

# T0 – Initial temperature.
#   Controls how freely bad moves are accepted at the start.
#   Higher T0 → more exploration early on.
#   Set to None to auto-compute:  T0 = 5 × average schedule cost.
T0 = None

# ALPHA – Geometric cooling ratio  (0 < alpha < 1).
#   Temperature is multiplied by alpha after every move:  T = alpha * T
#   Close to 1 → slow cooling (more exploration, longer runtime).
#   Set to None to auto-compute so T drops from T0 to T0/1000 over MAX_ITER steps.
ALPHA = None

# MAX_ITER – Total number of single bit-flip moves attempted.
#   2 000 000 takes roughly 5 seconds per run on these problems.
MAX_ITER = 2_000_000

# PENALTY – Constraint violation penalty λ.
#   Fitness function:  f(x) = cost(x) + PENALTY * violation(x)
#   where violation(x) = Σ |coverage_i(x) − 1| over all flights.
#   Set to None to auto-compute:  PENALTY = max schedule cost.
PENALTY = None


# ============================================================
# Data loader  –  written by user
# ============================================================

def prepare_data(filename):
    """
    Reads an OR-Library SPP file.

    Returns:
        n_flights   -> number of flights (rows of the coverage matrix)
        n_schedules -> number of schedules (columns of the coverage matrix)
        cost        -> numpy array (length n_schedules) of per-schedule costs
        rep_matrix  -> (n_flights x n_schedules) coverage matrix;
                       rep_matrix[i, j] = 1 if flight i is covered by schedule j
    """
    with open(filename, "r") as f:
        lines = f.readlines()

    first_line  = lines[0].split()
    n_flights   = int(first_line[0])
    n_schedules = int(first_line[1])

    cost       = np.zeros(n_schedules, dtype=int)
    rep_matrix = np.zeros((n_flights, n_schedules), dtype=int)

    for j in range(n_schedules):
        parts = list(map(int, lines[j + 1].split()))

        cost[j]             = parts[0]
        num_flights_covered = parts[1]
        flights_covered     = parts[2:]

        if len(flights_covered) != num_flights_covered:
            raise ValueError(
                f"Schedule {j}: expected {num_flights_covered} flights, "
                f"got {len(flights_covered)}"
            )

        for f in flights_covered:
            rep_matrix[f - 1, j] = 1   # convert to 0-indexed

    return n_flights, n_schedules, cost, rep_matrix


# ============================================================
# Internal helpers  (not intended to be called directly)
# ============================================================

def _build_col_flights(rep_matrix, n_schedules):
    """For each schedule j, return the list of flights it covers (0-indexed)."""
    return [list(np.where(rep_matrix[:, j] == 1)[0]) for j in range(n_schedules)]


def _build_row_schedules(rep_matrix, n_flights):
    """For each flight i, return the list of schedules that cover it."""
    return [list(np.where(rep_matrix[i, :] == 1)[0]) for i in range(n_flights)]


def _greedy_init(n_flights, n_schedules, col_flights, row_schedules, cost, rep_matrix):
    """
    Greedy-random initialisation: randomly cover all flights, then apply
    heuristic improvement to produce a valid partition (no over-coverage).
    """
    x         = [0] * n_schedules
    uncovered = set(range(n_flights))
    while uncovered:
        i = random.choice(list(uncovered))
        j = random.choice(row_schedules[i])
        x[j] = 1
        for f in col_flights[j]:
            uncovered.discard(f)
    return _heuristic_improvement(
        np.array(x, dtype=np.int8), n_flights, n_schedules,
        col_flights, cost, rep_matrix)


def _heuristic_improvement(x_in, n_flights, n_schedules, col_flights, cost, rep_matrix):
    """
    Algorithm 1 (Chu & Beasley [1], p.331): two-phase local search.

    Phase 1 – Remove redundant schedules (random order):
        Schedule j is redundant if every flight it covers is also covered
        by at least one other selected schedule (coverage >= 2).
        Removing it reduces cost without creating uncovered flights.

    Phase 2 – Repair uncovered flights:
        Greedily add the unselected schedule with the best ratio
            score = (# currently uncovered flights it covers) / cost
        until every flight is covered at least once.

    Phase 1 is applied twice (before and after Phase 2) to remove any
    new redundancies introduced by the greedy additions.
    """
    A   = rep_matrix.astype(np.int8)                   # (n_flights, n_schedules)
    x   = x_in.copy().astype(np.int32)
    cov = A @ x                                         # coverage counts, shape (n_flights,)
    col_flights_np = [np.array(col_flights[j], dtype=np.int32)
                      for j in range(n_schedules)]

    # ---- Phase 1: remove redundant schedules ----
    once_mask    = (cov == 1)
    once_per_col = once_mask.astype(np.int16) @ A      # (n_schedules,)
    candidates   = list(np.where((x > 0) & (once_per_col == 0))[0])
    random.shuffle(candidates)
    for j in candidates:
        rows_j = col_flights_np[j]
        if x[j] and np.all(cov[rows_j] > 1):
            x[j] = 0
            cov[rows_j] -= 1

    # ---- Phase 2: repair uncovered flights ----
    uncov    = (cov == 0)
    max_iter = n_flights + 5
    itr      = 0
    while uncov.any() and itr < max_iter:
        itr += 1
        n_covers  = uncov.astype(np.int16) @ A         # (n_schedules,)
        candidate = (x == 0) & (n_covers > 0)
        if not candidate.any():
            break
        scores = np.where(candidate, n_covers / (cost + 1.0), -1.0)
        best_j = int(np.argmax(scores))
        x[best_j] = 1
        cov[col_flights_np[best_j]] += 1
        uncov = (cov == 0)

    # ---- Phase 1 again ----
    once_mask    = (cov == 1)
    once_per_col = once_mask.astype(np.int16) @ A
    candidates   = list(np.where((x > 0) & (once_per_col == 0))[0])
    random.shuffle(candidates)
    for j in candidates:
        rows_j = col_flights_np[j]
        if x[j] and np.all(cov[rows_j] > 1):
            x[j] = 0
            cov[rows_j] -= 1

    return x.astype(np.int8)


# ============================================================
# Simulated Annealing  (no need to edit below here)
# ============================================================

def simulated_annealing(n_flights, n_schedules, cost, rep_matrix,
                         T0       = None,
                         alpha    = None,
                         max_iter = 2_000_000,
                         penalty  = None):
    """
    Run one SA trial and return (solution_vector, total_cost).

    Parameters
    ----------
    n_flights   : number of flights (rows)
    n_schedules : number of schedules (columns)
    cost        : 1-D array of schedule costs
    rep_matrix  : (n_flights × n_schedules) coverage matrix
    T0          : initial temperature  (None → 5 × mean cost)
    alpha       : cooling ratio        (None → auto)
    max_iter    : number of bit-flip iterations
    penalty     : constraint penalty λ (None → max cost)

    Returns
    -------
    (solution, cost_of_solution)
    solution is a binary array: solution[j] = 1 means schedule j is selected.
    """
    # Precompute adjacency lists for fast incremental updates in the main loop
    col_flights   = _build_col_flights(rep_matrix, n_schedules)
    row_schedules = _build_row_schedules(rep_matrix, n_flights)

    # Resolve auto parameters
    if penalty is None:
        penalty = float(np.max(cost))
    if T0 is None:
        T0 = float(np.mean(cost)) * 5.0
    if alpha is None:
        alpha = math.exp(math.log(0.001) / max_iter)

    # Start from a greedy feasible solution
    x   = _greedy_init(n_flights, n_schedules, col_flights, row_schedules,
                        cost, rep_matrix).tolist()
    cov = [0] * n_flights
    for j in range(n_schedules):
        if x[j]:
            for i in col_flights[j]:
                cov[i] += 1

    obj  = sum(int(cost[j]) for j in range(n_schedules) if x[j])
    viol = sum(abs(cov[i] - 1) for i in range(n_flights))
    f    = obj + penalty * viol

    best_x = x[:]
    best_f = f
    best_feasible_x   = x[:] if viol == 0 else None
    best_feasible_obj = obj  if viol == 0 else float('inf')

    T = T0

    # ---- Main SA loop ----
    for _ in range(max_iter):
        j = random.randint(0, n_schedules - 1)

        # Change in fitness for flipping schedule j on/off
        if x[j] == 0:                       # adding schedule j
            d_obj  = int(cost[j])
            d_viol = sum(abs(cov[i] + 1 - 1) - abs(cov[i] - 1)
                         for i in col_flights[j])
        else:                               # removing schedule j
            d_obj  = -int(cost[j])
            d_viol = sum(abs(cov[i] - 1 - 1) - abs(cov[i] - 1)
                         for i in col_flights[j])

        d_f = d_obj + penalty * d_viol

        # Metropolis: always accept improvements, sometimes accept worse moves
        if d_f <= 0 or (T > 1e-12 and random.random() < math.exp(-d_f / T)):
            if x[j] == 0:
                x[j] = 1
                for i in col_flights[j]: cov[i] += 1
            else:
                x[j] = 0
                for i in col_flights[j]: cov[i] -= 1

            obj  += d_obj
            viol += d_viol
            f     = obj + penalty * viol

            if f < best_f:
                best_f = f
                best_x = x[:]

            if viol == 0 and obj < best_feasible_obj:
                best_feasible_obj = obj
                best_feasible_x   = x[:]

        T *= alpha

    # Apply heuristic improvement to the best feasible solution found
    src    = best_feasible_x if best_feasible_x is not None else best_x
    result = _heuristic_improvement(
        np.array(src, dtype=np.int8),
        n_flights, n_schedules, col_flights, cost, rep_matrix)
    return result, int(np.dot(cost, result))


# ============================================================
# Main – load problems, run SA, collect and print results
# ============================================================

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sep = '=' * 65

    all_results = {}

    for filepath in PROBLEM_FILES:
        full_path   = os.path.join(script_dir, filepath)
        pname       = os.path.splitext(os.path.basename(filepath))[0]

        n_flights, n_schedules, cost, rep_matrix = prepare_data(full_path)

        print(f"\n{sep}")
        print(f"  Problem : {pname}   "
              f"(flights={n_flights}, schedules={n_schedules}, "
              f"max_cost={int(np.max(cost))})")
        print(sep)
        print(f"  Running SA  ({N_RUNS} independent runs) ...")
        print()

        costs = []
        for run in range(N_RUNS):
            random.seed(run * 7 + 13)
            np.random.seed(run * 7 + 13)

            t0 = time.time()
            _, total_cost = simulated_annealing(
                n_flights, n_schedules, cost, rep_matrix,
                T0       = T0,
                alpha    = ALPHA,
                max_iter = MAX_ITER,
                penalty  = PENALTY,
            )
            elapsed = time.time() - t0

            costs.append(total_cost)
            print(f"    run {run+1:2d}: cost = {total_cost:>8,}   ({elapsed:.1f}s)")

        costs_arr        = np.array(costs)
        mean, std        = costs_arr.mean(), costs_arr.std()
        best, worst      = int(costs_arr.min()), int(costs_arr.max())

        print(f"\n  Summary: mean={mean:.2f}  std={std:.2f}"
              f"  best={best}  worst={worst}")

        all_results[pname] = {'costs': costs,
                               'mean': mean, 'std': std,
                               'best': best, 'worst': worst}

    # ---- Final summary table ----
    print(f"\n\n{sep}")
    print(f"  SA RESULTS  –  {N_RUNS} Independent Runs")
    print(sep)
    print(f"  {'Problem':<12} {'Mean':>10} {'Std':>10} {'Best':>8} {'Worst':>8}")
    print("  " + "-" * 53)
    for pname, r in all_results.items():
        print(f"  {pname:<12} {r['mean']:>10.2f} {r['std']:>10.2f} "
              f"{r['best']:>8d} {r['worst']:>8d}")

    # ---- Save to file ----
    out_path = os.path.join(script_dir, 'results_sa.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(f"Simulated Annealing Results – {N_RUNS} runs\n")
        f.write(f"Parameters: T0={T0}  ALPHA={ALPHA}  "
                f"MAX_ITER={MAX_ITER}  PENALTY={PENALTY}\n")
        f.write("=" * 65 + "\n\n")
        for pname, r in all_results.items():
            f.write(f"Problem: {pname}\n")
            f.write(f"  mean={r['mean']:.2f}  std={r['std']:.2f}"
                    f"  best={r['best']}  worst={r['worst']}\n")
            f.write(f"  all costs: {r['costs']}\n\n")

    print(f"\nResults saved to: {out_path}")

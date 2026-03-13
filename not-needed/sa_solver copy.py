import math
import random
import time
import os

import numpy as np

PROBLEM_FILES = [
    'data/sppnw41.txt',
    'data/sppnw42.txt',
    'data/sppnw43.txt',
]

N_RUNS = 30
T0 = 20000
ALPHA = 0.999995
MAX_ITER = 100000
PENALTY = 10000

#Extract the data from the file
def prepare_data(filename: str):
   
    with open(filename, "r") as f:
        lines = f.readlines()

    # Number of flights and schedules
    n_flights, n_schedules = int(lines[0].split()[0]), int(lines[0].split()[1])
    cost       = np.zeros(n_schedules, dtype=int)
    rep_matrix = np.zeros((n_flights, n_schedules), dtype=int)

    for j in range(n_schedules):
        parts               = list(map(int, lines[j + 1].split()))
        # Cost of the schedule
        cost[j]             = parts[0]
        # Number of flights covered by the schedule
        num_covered         = parts[1]
        flights_covered     = parts[2:]

        if len(flights_covered) != num_covered:
            raise ValueError(f"Schedule {j}: expected {num_covered} flights, "
                             f"got {len(flights_covered)}")

        for i in flights_covered:
            rep_matrix[i - 1, j] = 1

    return n_flights, n_schedules, cost, rep_matrix
#Test
#data = prepare_data('data/sppnw41.txt')
#nflights, nschedules, cost, rep_matrix = data
# print(data)

def _build_col_flights(rep_matrix, n_schedules):
    #For each schedule j, return the list of flights it covers (0-indexed)
    return [list(np.where(rep_matrix[:, j] == 1)[0]) for j in range(n_schedules)]

def _build_row_schedules(rep_matrix, n_flights):
    #For each flight i, return the list of schedules that cover it.
    return [list(np.where(rep_matrix[i, :] == 1)[0]) for i in range(n_flights)]


def _pseudo_random_init(n_flights, n_schedules, col_flights, row_schedules):
    """
    Pseudo-random initialisation (adapted from Algorithm 2, Chu & Beasley [1], p.341).

    Generates an initial solution with as many flights covered as possible
    and guaranteed NO over-coverage (every selected flight has coverage exactly 1).

    Algorithm
    ---------
    1. Shuffle all flights into a random permutation.
    2. For each flight i (in shuffled order):
         - If already covered, skip.
         - Otherwise, look for a "safe" schedule: one that covers flight i
           but does NOT cover any flight already covered.
         - If at least one safe schedule exists, pick one at random and add it.
         - If no safe schedule exists: reshuffle the permutation, reset
           everything, and try again (up to MAX_RESTARTS times).
    3. If all restarts are exhausted, return the best attempt found.
       Any uncovered flights are left for the SA penalty function to handle.

    The no-over-coverage guarantee holds because we only add a schedule
    when all flights it covers are currently uncovered.
    """
    MAX_RESTARTS = 20

    for attempt in range(MAX_RESTARTS + 1):
        x       = [0] * n_schedules
        covered = set()

        perm = list(range(n_flights))
        random.shuffle(perm)

        stuck = False
        for i in perm:
            if i in covered:
                continue               # already covered by a previously added schedule

            # Schedules that cover flight i without touching any already-covered flight
            safe = [j for j in row_schedules[i]
                    if all(f not in covered for f in col_flights[j])]

            if safe:
                j = random.choice(safe)
                x[j] = 1
                for f in col_flights[j]:
                    covered.add(f)
            else:
                # No safe schedule for this flight in this ordering.
                # Reshuffle and start over to get another chance at full coverage.
                stuck = True
                break

        if not stuck:
            break   # completed the whole permutation without getting stuck

        # Exhausted all restarts — return whatever we have and let
        # the SA penalty function handle any remaining uncovered flights.

    return x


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

    # Start from a pseudo-random initial solution (no over-coverage by construction)
    x   = _pseudo_random_init(n_flights, n_schedules, col_flights, row_schedules)
    #'print('initial solution:', x)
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
        # Biased move selection: direct SA towards feasibility first.
        #   • Uncovered flights  → add a schedule that covers one of them
        #   • Overcovered flights → remove a selected schedule causing the over-coverage
        #   • Already feasible   → random flip for exploration / cost optimisation
        uncovered = [i for i in range(n_flights) if cov[i] == 0]
        overcovered = [i for i in range(n_flights) if cov[i] > 1]

        if uncovered:
            # Pick a random uncovered flight and flip on one of its schedules
            i = random.choice(uncovered)
            j = random.choice(row_schedules[i])
        elif overcovered:
            # Pick a random overcovered flight and flip off one of its active schedules
            i = random.choice(overcovered)
            cand = [j for j in row_schedules[i] if x[j] == 1]
            j = cand[random.randint(0, len(cand) - 1)] if cand else random.randint(0, n_schedules - 1)
        else:
            # Feasible — random flip for exploration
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

        #print('neighbour objective:', obj + d_obj,'neighbour violation:', viol + d_viol)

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

            #print('neuighbour selected:', x)
            #print('coverage:', cov)

            if viol == 0 and obj < best_feasible_obj:
                best_feasible_obj = obj
                best_feasible_x   = x[:]

        T *= alpha

    # Return the best feasible solution found during the run
    if best_feasible_x is not None:
        result = np.array(best_feasible_x, dtype=np.int8)
    else:
        # Fallback: SA never visited a feasible state (rare with a large enough
        # PENALTY).  Do a minimal greedy repair: for each uncovered flight,
        # add the cheapest schedule covering it.
        result = np.array(best_x, dtype=np.int8)
        cov_r  = [0] * n_flights
        for j in range(n_schedules):
            if result[j]:
                for i in col_flights[j]:
                    cov_r[i] += 1
        for i in range(n_flights):
            if cov_r[i] == 0:
                best_j = min(row_schedules[i], key=lambda j: cost[j])
                if result[best_j] == 0:
                    result[best_j] = 1
                    for f in col_flights[best_j]:
                        cov_r[f] += 1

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

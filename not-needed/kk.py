import random
import time
from typing import Optional, Tuple, List
import pathlib

import numpy as np

PROBLEM_FILES = [
    'data/sppnw41.txt',
    'data/sppnw42.txt',
    'data/sppnw43.txt',
]

N_RUNS = 30
POP_SIZE = 1000
N_GEN = 2000
crossover_rate = 0.85
PENALTY = 6000
PF = 0.45
max_passes = 200


#Extract the data from the file
def prepare_data(filename: str):
   
    with open(filename, "r") as f:
        lines = f.readlines()

    # Number of flights and schedules
    nflights, nschedules = int(lines[0].split()[0]), int(lines[0].split()[1])
    cost       = np.zeros(nschedules, dtype=int)
    representation_matrix = np.zeros((nflights, nschedules), dtype=int)

    for j in range(nschedules):
        parts               = list(map(int, lines[j + 1].split()))
        # Cost of the schedule
        cost[j]             = parts[0]
        # Number of flights covered by the schedule
        num_covered         = parts[1]
        flights_covered     = parts[2:]

        if len(flights_covered) != num_covered:
            raise ValueError(f"Schedule {j}: expected {num_covered} flights, got {len(flights_covered)}")

        for i in flights_covered:
            representation_matrix[i - 1, j] = 1

    return nflights, nschedules, cost, representation_matrix
#Test
#data = prepare_data('data/sppnw41.txt')
#nflights, nschedules, cost, representation_matrix = data
# print(data)
#print("number of flights:", nflights)
#print("number of schedules:", nschedules)
#print("cost:", cost)
#print("representation matrix:", representation_matrix)

def initial_population(schedules, pop_size):

    initial_population = []
    # Generate random solutions
    for _ in range(pop_size):
        individual = np.random.randint(0, 2, size=schedules)
        initial_population.append(individual)

    return initial_population
#test
#_, nschedules, _, _ = prepare_data('data/sppnw41.txt')
#population = initial_population(nschedules, 100)
#print("initial population:", population)

def flights_covered_by_schedule(representation_matrix, nschedules):
    #For each schedule j, return the list of flights it covers 
    return [list(np.where(representation_matrix[:, j] == 1)[0]) for j in range(nschedules)]

def schedules_covering_flight(representation_matrix, nflights):
    #For each flight i, return the list of schedules that cover it.
    return [list(np.where(representation_matrix[i, :] == 1)[0]) for i in range(nflights)]


def calculate_fitness(population, cost, representation_matrix, penalty, flights):

    total_fitness = []
    for i in range(len(population)):
        curr_cost = np.sum(population[i] * cost)
        # calculate coverage for each flight
        cov = representation_matrix @ population[i]

        violations = sum(abs(c - 1) for c in cov)
        total_fitness.append(curr_cost + penalty * violations)
    return total_fitness


def tournament_selection(population, fitness, n_parents, k=2):
    parents = []
    for _ in range(n_parents):
        # pick k random indices
        candidates = random.sample(range(len(population)), k)
        # find which candidate has the best (lowest) fitness
        best = candidates[0]
        for c in candidates[1:]:
            if fitness[c] < fitness[best]:
                best = c
        parents.append(population[best])
    return parents


def one_point_crossover(parent1, parent2, crossover_rate):
    if random.random() > crossover_rate:
        return parent1.copy(), parent2.copy()

    n = len(parent1)
    cut = random.randint(1, n - 1)

    child1 = np.concatenate([parent1[:cut], parent2[cut:]])
    child2 = np.concatenate([parent2[:cut], parent1[cut:]])
    return child1, child2


def uniform_crossover(parent1, parent2, crossover_rate):
    if random.random() > crossover_rate:
        return parent1.copy(), parent2.copy()

    mask   = np.random.randint(0, 2, size=len(parent1))
    child1 = np.where(mask, parent1, parent2)
    child2 = np.where(mask, parent2, parent1)
    return child1, child2


def produce_children(parents, pop_size, crossover_rate):
    children = []
    while len(children) < pop_size:
        # randomly select 2 parents
        idx1, idx2 = random.sample(range(len(parents)), 2)
        #c1, c2 = one_point_crossover(parents[idx1], parents[idx2], crossover_rate)
        c1, c2 = uniform_crossover(parents[idx1], parents[idx2], crossover_rate)
        children.append(c1)
        if len(children) < pop_size:
            children.append(c2)
    return children


def bit_flip_mutate(individual, mutation_rate):
    mutant = individual.copy()
    for j in range(len(mutant)):
        if random.random() < mutation_rate:
            mutant[j] = 1 - mutant[j]
    return mutant


def single_bit_mutate(individual):
    mutant = individual.copy()
    bit = random.randint(0, len(mutant) - 1)
    mutant[bit] = 1 - mutant[bit]
    return mutant

def mutate_population(children, mutation_rate):
    mutated = []
    for child in children:
        mutated.append(single_bit_mutate(child))
    return mutated

def heuristic_improvement(x_in, n_flights, cost, representation_matrix, col_rows_np):
    """
    Algorithm 1: Heuristic Improvement Operator (Chu & Beasley [1], p.331).

    Phase 1 – Remove redundant columns (random order).
    Phase 2 – Repair uncovered rows (greedy by score = covers / cost).
    Phase 1 again – Remove redundancies created by Phase 2.
    """
    A            = representation_matrix
    costs        = cost
    m            = n_flights

    x   = x_in.copy().astype(np.int32)
    cov = A @ x

    # Phase 1: remove redundant columns
    once_mask    = (cov == 1)
    once_per_col = once_mask.astype(np.int16) @ A
    candidates   = list(np.where((x > 0) & (once_per_col == 0))[0])
    random.shuffle(candidates)
    for j in candidates:
        rows_j = col_rows_np[j]
        if x[j] and np.all(cov[rows_j] > 1):
            x[j] = 0
            cov[rows_j] -= 1

    # Phase 2: repair uncovered rows (only add columns that won't create over-coverage)
    uncov = (cov == 0)
    _max_p2 = m + 5
    _p2_iter = 0
    while uncov.any() and _p2_iter < _max_p2:
        _p2_iter += 1
        n_covers  = uncov.astype(np.int16) @ A
        already_covered = (cov > 0).astype(np.int16) @ A
        safe = (already_covered == 0)
        candidate = (x == 0) & (n_covers > 0) & safe
        if not candidate.any():
            candidate = (x == 0) & (n_covers > 0)
            if not candidate.any():
                break
        scores = np.where(candidate, n_covers / (costs + 1.0), -1.0)
        top_val = scores.max()
        ties = np.where(scores >= top_val - 1e-12)[0]
        best_j = int(random.choice(ties))
        x[best_j] = 1
        cov[col_rows_np[best_j]] += 1
        uncov = (cov == 0)

    # Phase 1 again
    once_mask    = (cov == 1)
    once_per_col = once_mask.astype(np.int16) @ A
    candidates   = list(np.where((x > 0) & (once_per_col == 0))[0])
    random.shuffle(candidates)
    for j in candidates:
        rows_j = col_rows_np[j]
        if x[j] and np.all(cov[rows_j] > 1):
            x[j] = 0
            cov[rows_j] -= 1

    # Phase 3: resolve remaining over-coverage by column swapping
    overcov_rows = np.where(cov > 1)[0]
    for _ in range(m * 2):
        if len(overcov_rows) == 0:
            break
        row_i = random.choice(overcov_rows)
        covering = list(np.where((x == 1) & (A[row_i] == 1))[0])
        if len(covering) < 2:
            continue
        drop_j = max(covering, key=lambda j: costs[j])
        x[drop_j] = 0
        cov[col_rows_np[drop_j]] -= 1

        # Phase 2 mini: repair any newly uncovered rows (safe adds only)
        uncov = (cov == 0)
        repair_iter = 0
        while uncov.any() and repair_iter < m + 5:
            repair_iter += 1
            n_covers  = uncov.astype(np.int16) @ A
            already_covered = (cov > 0).astype(np.int16) @ A
            safe = (already_covered == 0)
            candidate = (x == 0) & (n_covers > 0) & safe
            if not candidate.any():
                candidate = (x == 0) & (n_covers > 0)
                if not candidate.any():
                    break
            scores = np.where(candidate, n_covers / (costs + 1.0), -1.0)
            top_val = scores.max()
            ties = np.where(scores >= top_val - 1e-12)[0]
            pick = int(random.choice(ties))
            x[pick] = 1
            cov[col_rows_np[pick]] += 1
            uncov = (cov == 0)

        # Phase 1 mini: remove any new redundancy
        once_mask2    = (cov == 1)
        once_per_col2 = once_mask2.astype(np.int16) @ A
        cands2 = list(np.where((x > 0) & (once_per_col2 == 0))[0])
        random.shuffle(cands2)
        for jj in cands2:
            if x[jj] and np.all(cov[col_rows_np[jj]] > 1):
                x[jj] = 0
                cov[col_rows_np[jj]] -= 1

        overcov_rows = np.where(cov > 1)[0]

    return x.astype(np.int8)

def pseudo_random_init(nflights, nschedules, col_rows, row_cols):
    """
    Algorithm 2 (Chu & Beasley [1], p.341): Pseudo-random initialisation.

    1. S = empty, U = all rows (I)
    2. Repeat until U = empty:
       a. Randomly select a row i in U
       b. Randomly select a column j in alpha_i such that beta_j ∩ (I - U) = empty
       c. If j exists: add j to S, set U = U - beta_j
       d. Else: set U = U - {i}
    """
    x         = np.zeros(nschedules, dtype=np.int8)
    uncovered = set(range(nflights))

    while uncovered:
        i = random.choice(list(uncovered))

        safe = [j for j in row_cols[i] if all(r in uncovered for r in col_rows[j])]

        if safe:
            j = random.choice(safe)
            x[j] = 1
            for r in col_rows[j]:
                uncovered.discard(r)
        else:
            uncovered.discard(i)

    return x

def stochastic_ranking(objectives, violations, Pf=0.45, max_passes=20):
    """
    Modified bubble sort: both feasible -> compare by objective;
    at least one infeasible -> with prob Pf compare by objective,
    else compare by violation. Returns indices sorted best-first.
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

def improved_bga(nflights, nschedules, cost, representation_matrix, pop_size, n_gen, crossover_rate, penalty, Pf):
    """
    Improved BGA for the Set Partitioning Problem.

    Same structure as the standard BGA but with three improvements:
      1. Pseudo-random initialisation (Algorithm 2 [1])
      2. Stochastic ranking for parent selection ([2])
      3. Heuristic improvement applied to every offspring (Algorithm 1 [1])
    """
    pm      = 1.0 / nschedules

    col_flights   = schedules_covering_flight(representation_matrix, nflights)
    row_schedules = flights_covered_by_schedule(representation_matrix, nschedules)
    col_rows_np   = [np.array(cr, dtype=np.int32) for cr in col_flights]
    A             = representation_matrix.astype(np.int8)
    n_parents     = pop_size

    # STEP 1 – Pseudo-random initialisation (IMPROVEMENT 1)
    population = [pseudo_random_init(nflights, nschedules, col_flights, row_schedules) for _ in range(pop_size)]

    # STEP 2 – Evaluate fitness of initial population
    fitness = calculate_fitness(population, cost, representation_matrix, penalty, nflights)

    # STEP 3 – Evolution loop
    for gen in range(n_gen):

        # 3a – Stochastic ranking for selection (IMPROVEMENT 2)
        objectives = [int(np.dot(cost, x)) for x in population]
        violations = [int(np.sum(np.abs(representation_matrix @ x - 1))) for x in population]
        order = stochastic_ranking(objectives, violations, Pf, max_passes)
        sr_fitness = [0.0] * pop_size
        for rank, idx in enumerate(order):
            sr_fitness[idx] = float(rank)

        # 3b – Select parents (tournament, k=2)
        parents = tournament_selection(population, sr_fitness, n_parents, k=2)

        # 3c – Produce children (uniform crossover)
        children = produce_children(parents, pop_size, crossover_rate)

        # 3d – Mutate children (single-bit)
        children = mutate_population(children, pm)

        # 3e – Heuristic improvement on every child (IMPROVEMENT 3)
        children = [heuristic_improvement(c, nflights, cost, A, col_rows_np) for c in children]

        # 3f – Evaluate fitness of children
        child_fitness = calculate_fitness(children, cost, representation_matrix, penalty, nflights)

        # 3g – Replace: combine old + children, keep best pop_size (mu+lambda)
        combined_pop     = population + children
        combined_fitness = fitness + child_fitness

        paired = list(zip(combined_fitness, combined_pop))
        paired.sort(key=lambda x: x[0])

        fitness    = [f for f, _ in paired[:pop_size]]
        population = [ind for _, ind in paired[:pop_size]]

    # OUTPUT – best individual
    best_x    = population[0]
    best_cost = int(np.dot(cost, best_x))
    return best_x, best_cost

if __name__ == '__main__':
    sep = '=' * 65
    all_results = {}

    for filepath in PROBLEM_FILES:        
        nflights, nschedules, cost, representation_matrix = prepare_data(filepath)

        print(f"\n{sep}")
        print(f"  Problem : {filepath}   "
              f"(flights={nflights}, schedules={nschedules}, max_cost={int(np.max(cost))}, penalty={PENALTY}, Pf={PF}, crossover_rate={crossover_rate})")
        print(sep)
        print(f"  Running IBGA  ({N_RUNS} independent runs) ...")
        print()

        costs = []
        solutions = []
        for run in range(N_RUNS):
            random.seed(run * 7 + 13)
            np.random.seed(run * 7 + 13)

            t0 = time.time()
            best_x, run_cost = improved_bga(nflights, nschedules,
                                             cost, representation_matrix,
                                             POP_SIZE, N_GEN, crossover_rate, PENALTY, PF)
            elapsed = time.time() - t0

            viols    = int(np.sum(np.abs(representation_matrix @ best_x - 1)))
            feasible = "YES" if viols == 0 else "NO"
            selected = list(np.where(best_x == 1)[0])

            costs.append(run_cost)
            solutions.append(best_x)
            print(f"    run {run+1:2d}: cost={run_cost:>8,}  "
                  f"schedules={selected}  "
                  f"violations={viols}  feasible={feasible}  "
                  f"({elapsed:.1f}s)")

        costs_arr = np.array(costs)
        mean, std = costs_arr.mean(), costs_arr.std()
        best, worst = costs_arr.min(), costs_arr.max()

        feasibilities = [int(np.sum(np.abs(representation_matrix @ x - 1))) == 0
                         for x in solutions]
        n_feasible    = sum(feasibilities)

        feasible_costs = [c for c, f in zip(costs, feasibilities) if f]
        if feasible_costs:
            f_best = min(feasible_costs)
            f_mean = np.mean(feasible_costs)
        else:
            f_best = -1
            f_mean = -1

        print(f"\n  Summary: mean={mean:.2f}  std={std:.2f}"
              f"  best={best}  worst={worst}")
        print(f"  Feasible: {n_feasible}/{N_RUNS}"
              f"  best_feasible={f_best}  mean_feasible={f_mean:.2f}")

        all_results[pname] = {
            'costs': costs, 'solutions': solutions,
            'feasibilities': feasibilities,
            'mean': mean, 'std': std, 'best': int(best), 'worst': int(worst),
            'n_feasible': n_feasible,
        }

    # ---- Final summary table ----
    print(f"\n\n{sep}")
    print(f"  IBGA RESULTS  –  {N_RUNS} Independent Runs")
    print(sep)
    print(f"  {'Problem':<12} {'Mean':>10} {'Std':>10} {'Best':>8} {'Worst':>8} {'Feasible':>10}")
    print("  " + "-" * 65)
    for pname, r in all_results.items():
        print(f"  {pname:<12} {r['mean']:>10.2f} {r['std']:>10.2f} "
              f"{r['best']:>8d} {r['worst']:>8d} "
              f"{r['n_feasible']:>5d}/{N_RUNS}")

    # ---- Save to file ----
    out_path = pathlib.Path('results/results_ibga.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(f"Improved BGA Results – {N_RUNS} runs\n")
        f.write(f"Parameters: POP_SIZE={POP_SIZE}  N_GEN={N_GEN}  PF={PF}\n")
        f.write("=" * 65 + "\n\n")
        for pname, r in all_results.items():
            f.write(f"Problem: {pname}\n")
            f.write(f"  mean={r['mean']:.2f}  std={r['std']:.2f}"
                    f"  best={r['best']}  worst={r['worst']}"
                    f"  feasible={r['n_feasible']}/{N_RUNS}\n")
            f.write(f"  all costs: {r['costs']}\n")
            for i, x in enumerate(r['solutions']):
                selected = list(np.where(x == 1)[0])
                feas = "YES" if r['feasibilities'][i] else "NO"
                f.write(f"  run {i+1:2d}: schedules={selected}  feasible={feas}\n")
            f.write("\n")

    print(f"\nResults saved to: {out_path}")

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
N_GEN = 200
crossover_rate = 0.85
PENALTY = 6000
stochastic_pf = 0.45
max_stoc_itr = 200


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

        #violation per flight
        violations = sum(abs(c - 1) for c in cov)
        total_fitness.append(curr_cost + penalty * violations) #try diff penalties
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

#Psedo random initialisation, following paper algorithm
def pseudo_random_initialisation(nflights, nschedules, col_rows, row_cols):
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

#stochastic ranking
def stochastic_ranking(objectives, violations, stochastic_pf, max_stoc_itr):
    
    N        = len(objectives)
    order    = list(range(N))
    n_passes = min(N, max_stoc_itr)

    for _ in range(n_passes):
        swapped = False
        for k in range(N - 1):
            i1, i2     = order[k], order[k + 1]
            phi1, phi2 = float(violations[i1]), float(violations[i2])
            f1,   f2   = float(objectives[i1]), float(objectives[i2])

            if phi1 == 0 and phi2 == 0:
                swap = f1 > f2
            else:
                swap = (f1 > f2) if random.random() < stochastic_pf else (phi1 > phi2)

            if swap:
                order[k], order[k + 1] = order[k + 1], order[k]
                swapped = True

        if not swapped:
            break

    return order

def heuristic_improvement(x_in, nschedules, cost, col_rows, row_cols):
    x  = x_in.copy().astype(np.int8)
    wi = np.zeros(len(row_cols), dtype=np.int32)
    for j in range(nschedules):
        if x[j]:
            for r in col_rows[j]:
                wi[r] += 1

    # DROP procedure (steps 2-8)
    S = list(np.where(x == 1)[0])
    T = S.copy()
    random.shuffle(T)
    for j in T:
        if all(wi[r] >= 2 for r in col_rows[j]):
            S.remove(j)
            x[j] = 0
            for r in col_rows[j]:
                wi[r] -= 1

    # ADD procedure (steps 9-17)
    U = set(i for i in range(len(row_cols)) if wi[i] == 0)
    V = list(U)
    random.shuffle(V)
    while V:
        i = V.pop()
        if wi[i] > 0:
            continue

        valid = []
        for j in row_cols[i]:
            if x[j] == 1:
                continue
            beta_j = col_rows[j]
            if all(wi[r] == 0 for r in beta_j):
                score = cost[j] / len(beta_j)
                valid.append((j, score))

        if valid:
            best_j = min(valid, key=lambda t: t[1])[0]
            x[best_j] = 1
            S.append(best_j)
            for r in col_rows[best_j]:
                wi[r] += 1
                U.discard(r)
            V = [v for v in V if wi[v] == 0]

    return x

def improved_binary_genetic_algorithm(nflights, nschedules, cost, representation_matrix, pop_size, n_gen, crossover_rate, penalty, stochastic_pf):

    mutation_rate= 1.0 / nschedules

    row_cols = schedules_covering_flight(representation_matrix, nflights)
    col_rows = flights_covered_by_schedule(representation_matrix, nschedules)
    nparents = pop_size

    # Pseudo random initialisation
    population = [pseudo_random_initialisation(nflights, nschedules, col_rows, row_cols) for _ in range(pop_size)]

    # fitness for initial population
    fitness = calculate_fitness(population, cost, representation_matrix, penalty, nflights)

    # Evolution loop
    for gen in range(n_gen):

        #stochastic ranking
        objectives = [int(np.dot(cost, x)) for x in population]
        violations = [int(np.sum(np.abs(representation_matrix @ x - 1))) for x in population]
        order = stochastic_ranking(objectives, violations, stochastic_pf, max_stoc_itr)

        ranking_fitness = [0.0] * pop_size
        for rank, idx in enumerate(order):
            ranking_fitness[idx] = float(rank)

        # Select parents (tournament, k=2)
        parents = tournament_selection(population, ranking_fitness, nparents, k=2)

        # Produce children (uniform crossover)
        children = produce_children(parents, pop_size, crossover_rate)

        # Mutate children (single-bit)
        children = mutate_population(children, mutation_rate)

        # Heuristic improvement on every child
        children = [heuristic_improvement(c, nschedules, cost, col_rows, row_cols) for c in children]

        # Evaluate fitness of children
        child_fitness = calculate_fitness(children, cost, representation_matrix, penalty, nflights)

        # Replace: combine old + children, keep best pop_size (mu+lambda)
        combined_pop     = population + children
        combined_fitness = fitness + child_fitness

        paired = list(zip(combined_fitness, combined_pop))
        paired.sort(key=lambda x: x[0])

        fitness    = [f for f, _ in paired[:pop_size]]
        population = [ind for _, ind in paired[:pop_size]]

    # best solution
    best_x    = population[0]
    best_cost = int(np.dot(cost, best_x))
    return best_x, best_cost

if __name__ == '__main__':
    sep = '=' * 65
    all_results = {}

    for filepath in PROBLEM_FILES:        
        nflights, nschedules, cost, representation_matrix = prepare_data(filepath)

        print(f"\n{sep} Problem : {filepath} (flights={nflights}, schedules={nschedules}) \n{sep}")
        print(f"  Running IBGA {N_RUNS} independent runs")
        print()

        costs = []
        solutions = []
        feasibilities = []
        for run in range(N_RUNS):
            random.seed(run * 23)
            np.random.seed(run * 23)

            t0 = time.time()
            best_x, best_cost = improved_binary_genetic_algorithm(nflights, nschedules, cost, representation_matrix, POP_SIZE, N_GEN, crossover_rate, PENALTY, stochastic_pf)
            elapsed = time.time() - t0

            viols    = int(np.sum(np.abs(representation_matrix @ best_x - 1)))
            feasible = "YES" if viols == 0 else "NO"
            temp = True if feasible == "YES" else False
            feasibilities.append(temp)
            selected = [int(i) for i in np.where(best_x == 1)[0]]

            costs.append(best_cost)
            solutions.append(best_x)
            print(f"    run {run+1:2d}: cost={best_cost:>8,}  selected={str(selected):<30}  viols={viols:<2}  feasible={feasible}  ({elapsed:.1f}s)")

        costs_arr = np.array(costs)
        mean, std = costs_arr.mean(), costs_arr.std()
        best, worst = costs_arr.min(), costs_arr.max()                                                                  #for each solution in the population
        nfeasible    = sum(feasibilities)

        feasible_costs = [c for c, f in zip(costs, feasibilities) if f]
        if feasible_costs:
            f_best = min(feasible_costs)
            f_mean = np.mean(feasible_costs)
        else:
            f_best = -1
            f_mean = -1

        print(f"\n  Summary: mean={mean:.2f}  std={std:.2f} best={best}  worst={worst} feasible={nfeasible}/{N_RUNS} best_feasible={f_best}  mean_feasible={f_mean:.2f}")

        all_results[filepath] = {'costs': costs, 'solutions': solutions, 'feasibilities': feasibilities, 'mean': mean, 'std': std, 'best': int(best), 'worst': int(worst), 'n_feasible': nfeasible}

    # ---- Final summary table ----
    print(f"\n\n{sep}")
    print(f"  IBGA RESULTS  –  {N_RUNS} Independent Runs \n{sep}")
    print(f"  {'Problem':<12} {'Mean':>10} {'Std':>10} {'Best':>8} {'Worst':>8} {'Feasible':>10}")
    print("  " + "-" * 65)
    for filepath, r in all_results.items():
        print(f"  {filepath:<12} {r['mean']:>10.2f} {r['std']:>10.2f} "
              f"{r['best']:>8d} {r['worst']:>8d} "
              f"{r['n_feasible']:>5d}/{N_RUNS}")

    # ---- Save to file ----
    out_path = pathlib.Path('../results/results_ibga.txt')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(f"Improved BGA Results – {N_RUNS} runs\n")
        f.write(f"Parameters: POP_SIZE={POP_SIZE}  N_GEN={N_GEN}  stochastic_pf={stochastic_pf}\n")
        f.write("=" * 65 + "\n\n")
        for filepath, r in all_results.items():
            f.write(f"Problem: {filepath}\n")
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

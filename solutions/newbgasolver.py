import random
import time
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


def binary_generic_algorithm(nflights, nschedules, cost, representation_matrix, pop_size, generations, crossover_rate, penalty, verbose=False, print_every=50):

    mutation_rate= 1.0 / nschedules
    n_parents = pop_size

    # Initialise the population
    population = initial_population(nschedules, pop_size)

    # Evaluate fitness of initial population
    fitness = calculate_fitness(population, cost, representation_matrix, penalty, nflights)

    # Evolution loop
    for gen in range(generations):

        # Select parents (tournament, k=2)
        parents = tournament_selection(population, fitness, n_parents, k=2)

        # Recombine parents to produce children
        children = produce_children(parents, pop_size, crossover_rate)

        # Mutate children
        children = mutate_population(children, mutation_rate)

        # Evaluate fitness of children
        child_fitness = calculate_fitness(children, cost, representation_matrix, penalty, nflights)

        combined_pop     = population + children
        combined_fitness = fitness + child_fitness

        paired = list(zip(combined_fitness, combined_pop))
        paired.sort(key=lambda x: x[0])

        fitness    = [f for f, _ in paired[:pop_size]]
        population = [ind for _, ind in paired[:pop_size]]

        if verbose and (gen + 1) % print_every == 0:
            best_fit = fitness[0]
            best_ind = population[0]
            raw_cost = int(sum(cost[j] for j in range(nschedules) if best_ind[j] == 1))
            print(f"    gen {gen+1:4d}: fitness={best_fit:>12,.0f}  cost={raw_cost:>8,}")

    # OUTPUT – best individual
    best_x    = population[0]
    best_cost = int(sum(cost[j] for j in range(nschedules) if best_x[j] == 1))
    return best_x, best_cost

if __name__ == '__main__':
    sep = '=' * 65
    all_results = {}

    for filepath in PROBLEM_FILES:
        nflights, nschedules, cost, representation_matrix = prepare_data(filepath)

        col_flights = flights_covered_by_schedule(representation_matrix, nschedules)
        #print("col_flights:", col_flights)

        print(f"\n{sep}")
        print(f"  Problem : {filepath}   (flights={nflights}, schedules={nschedules}, max_cost={int(np.max(cost))})")
        print(sep)
        print(f"  Running standard BGA {N_RUNS} independent runs: \n")

        run_costs = []
        for run in range(N_RUNS):
            random.seed(run * 23)
            np.random.seed(run * 23)

            t0 = time.time()
            best_x, run_cost = binary_generic_algorithm(nflights, nschedules, cost, representation_matrix, POP_SIZE, N_GEN, crossover_rate, PENALTY)
            elapsed = time.time() - t0

            cov = [0] * nflights
            for j in range(nschedules):
                if best_x[j] == 1:
                    for i in range(nflights):
                        if representation_matrix[i, j] == 1:
                            cov[i] += 1
            violations = sum(abs(c - 1) for c in cov)
            covered    = sum(1 for c in cov if c == 1)
            feas       = "YES" if violations == 0 else "NO"

            run_costs.append(run_cost)
            print(f"    run {run+1:2d}: cost={run_cost:>8,}  covered={covered}/{nflights}  violations={violations:<4d}  feasible={feas:<3s}  ({elapsed:.1f}s)")

        costs_arr = np.array(run_costs)
        mean  = costs_arr.mean()
        std   = costs_arr.std()
        best  = int(costs_arr.min())
        worst = int(costs_arr.max())

        print(f"\n  Summary: mean={mean:.2f}  std={std:.2f} best={best}  worst={worst}")

        all_results[filepath] = {
            'costs': run_costs,
            'mean': mean, 'std': std, 'best': best, 'worst': worst
        }

    print(f"\n\n{sep}")
    print(f"  BGA RESULTS  –  {N_RUNS} Independent Runs")
    print(sep)
    print(f"  {'Problem':<12} {'Mean':>10} {'Std':>10} {'Best':>8} {'Worst':>8}")
    print("  " + "-" * 53)
    for filepath, r in all_results.items():
        print(f"  {filepath:<12} {r['mean']:>10.2f} {r['std']:>10.2f} {r['best']:>8d} {r['worst']:>8d}")


    out_path = pathlib.Path('results/standard_bga/results_standard_bga.txt')
    with open(out_path, 'a', encoding='utf-8') as f:
        f.write(f"Standard BGA Results – {N_RUNS} runs\n")
        f.write(f"Parameters: POP_SIZE={POP_SIZE}  N_GEN={N_GEN}  PENALTY={PENALTY}\n")
        f.write("=" * 65 + "\n\n")
        for filepath, r in all_results.items():
            f.write(f"Problem: {filepath}\n")
            f.write(f"  mean={r['mean']:.2f}  std={r['std']:.2f}"
                    f"  best={r['best']}  worst={r['worst']}\n")
            f.write(f"  all costs: {r['costs']}\n\n")

    print(f"\nResults saved to: {out_path}")

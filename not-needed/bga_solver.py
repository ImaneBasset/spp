import random
import time
import os
from typing import Optional, Tuple, List

import numpy as np

PROBLEM_FILES = [
    'data/sppnw41.txt',
     'data/sppnw42.txt',
     'data/sppnw43.txt',
]

N_RUNS = 30
POP_SIZE = 100
N_GEN = 500
PC = 0.85
PM = None
PENALTY = None

#Extract the data from the file
def prepare_data(filename):
   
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


def initial_population(schedules, pop_size):

    initial_population = []
    # Generate random solutions
    for _ in range(pop_size):
        individual = np.random.randint(0, 2, size=schedules)
        initial_population.append(individual)

    return initial_population
    
def cal_fitness(population, cost, rep_matrix, penalty):
    """
    Calculate fitness for each individual in the population.
    fitness(x) = cost(x)  +  penalty * sum_i ( a_i · x  -  1 )^2
    """
    pop_arr    = np.array(population, dtype=np.int32)
    total_cost = pop_arr @ cost                        # x · c  for each individual
    coverage   = pop_arr @ rep_matrix.T                # A·x    shape (pop_size, n_flights)
    violations = ((coverage - 1) ** 2).sum(axis=1)    # sum of squared row violations
    return total_cost + penalty * violations


def truncation_select(population, rate=0.3):
    """
    Truncation selection: return the top `rate` fraction of the population.
    Population must already be sorted best-first before calling this.
    """
    n_parents = max(2, int(len(population) * rate))
    return population[:n_parents]

def tournament_select(population, fitness, n_parents, k=2):
    """
    Binary tournament selection.
    Randomly pick k individuals, the one with the lowest fitness wins.
    Repeat n_parents times to build the parent pool.
    """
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

def one_point_crossover(parent1, parent2, pc):
    """
    1-point crossover: pick a random cut point, swap the tails of both parents.
    Applied with probability pc; otherwise return unmodified copies.
    """
    if random.random() > pc:
        return parent1.copy(), parent2.copy()

    cut    = random.randint(1, len(parent1) - 1)
    child1 = np.concatenate([parent1[:cut], parent2[cut:]])
    child2 = np.concatenate([parent2[:cut], parent1[cut:]])
    return child1, child2


def bit_flip_mutate(individual, pm):
    """
    Bit-flip mutation: each bit is independently flipped with probability pm.
    Standard rate pm = 1/n means on average one bit is flipped per individual.
    """
    mutant    = individual.copy()
    flip_mask = np.random.rand(len(mutant)) < pm
    mutant[flip_mask] ^= 1
    return mutant

def single_bit_mutate(individual):
    mutant = individual.copy()
    bit = random.randint(0, len(mutant) - 1)
    mutant[bit] = 1 - mutant[bit]
    return mutant


def standard_bga(n_flights, n_schedules, cost, rep_matrix, pop_size=100, n_gen=500, pc=0.85, pm=None, penalty=None):
    """
    Standard BGA for the Set Partitioning Problem.

    Follows the generic EA loop:

        Generate initial population          (random binary strings)
        Evaluate fitness of initial population
        repeat
            Select parents                   (truncation – top 30%)
            Recombine parents → children     (1-point crossover, prob pc)
            Mutate children                  (bit-flip, prob pm = 1/n per bit)
            Evaluate fitness of children
            Replace population by children   (mu+lambda: keep best pop_size)
        until max generations reached

    """
    if pm      is None: pm      = 1.0 / n_schedules
    if penalty is None: penalty = float(np.max(cost))

    # ------------------------------------------------------------------
    # STEP 1 – Generate initial population  (random, may be infeasible)
    # ------------------------------------------------------------------
    # A population is a bunch of individuals. Each individual is a solution of size n_schedules.
    population = initial_population(n_schedules, pop_size)

    # ------------------------------------------------------------------
    # STEP 2 – Evaluate fitness of the initial population
    # ------------------------------------------------------------------
    fitness = cal_fitness(population, cost, rep_matrix, penalty)

    # sort best-first (lowest fitness = lower cost + fewer violations)
    order      = np.argsort(fitness)
    population = [population[i] for i in order]
    fitness    = fitness[order]

    # ------------------------------------------------------------------
    # STEP 3 – repeat … until max generations reached
    # ------------------------------------------------------------------
    for _ in range(n_gen):

        # --------------------------------------------------------------
        # STEP 3a – Select parents  (truncation: keep top 30%)
        # --------------------------------------------------------------
        parents = tournament_select(population, fitness, len(population), k=2)

        # --------------------------------------------------------------
        # STEP 3b – Recombine parents to produce children  (1-point)
        # --------------------------------------------------------------
        children: List[np.ndarray] = []
        while len(children) < pop_size:
            idx1, idx2 = random.sample(range(len(parents)), 2)
            c1, c2     = one_point_crossover(parents[idx1], parents[idx2], pc)
            children.append(c1)
            if len(children) < pop_size:
                children.append(c2)

        # --------------------------------------------------------------
        # STEP 3c – Mutate children  (bit-flip, pm = 1/n per bit)
        # --------------------------------------------------------------
        children = [single_bit_mutate(c) for c in children]

        # --------------------------------------------------------------
        # STEP 3d – Evaluate fitness of children
        # --------------------------------------------------------------
        child_fitness = cal_fitness(children, cost, rep_matrix, penalty)

        # --------------------------------------------------------------
        # STEP 3e – Replace: combine old + children, keep best pop_size
        #           (mu + lambda selection)
        # --------------------------------------------------------------
        combined_pop     = population + children
        combined_fitness = np.concatenate([fitness, child_fitness])

        order      = np.argsort(combined_fitness)
        population = [combined_pop[i] for i in order[:pop_size]]
        fitness    = combined_fitness[order[:pop_size]]

    # ------------------------------------------------------------------
    # OUTPUT – best individual (population is sorted, index 0 is best)
    # ------------------------------------------------------------------
    best_x   = population[0]
    best_obj = int(np.dot(cost, best_x))
    return best_x, best_obj


# ============================================================
# Main – load problems, run BGA, report results
# ============================================================

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sep = '=' * 65

    all_results = {}

    for filepath in PROBLEM_FILES:
        full_path = os.path.join(script_dir, filepath)
        n_flights, n_schedules, cost, rep_matrix = prepare_data(full_path)
        pname = os.path.splitext(os.path.basename(filepath))[0]

        print(f"\n{sep}")
        print(f"  Problem : {pname}   "
              f"(flights={n_flights}, schedules={n_schedules}, "
              f"max_cost={int(np.max(cost))})")
        print(sep)
        print(f"  Running standard BGA  ({N_RUNS} independent runs) ...\n")

        run_costs = []
        for run in range(N_RUNS):
            random.seed(run * 7 + 13)
            np.random.seed(run * 7 + 13)

            t0 = time.time()
            _, run_cost = standard_bga(n_flights, n_schedules, cost, rep_matrix,
                                       pop_size = POP_SIZE,
                                       n_gen    = N_GEN,
                                       pc       = PC,
                                       pm       = PM,
                                       penalty  = PENALTY)
            elapsed = time.time() - t0

            run_costs.append(run_cost)
            print(f"    run {run+1:2d}: cost = {run_cost:>8,}   ({elapsed:.1f}s)")

        costs_arr = np.array(run_costs)
        mean  = costs_arr.mean()
        std   = costs_arr.std()
        best  = int(costs_arr.min())
        worst = int(costs_arr.max())

        print(f"\n  Summary: mean={mean:.2f}  std={std:.2f}  "
              f"best={best}  worst={worst}")

        all_results[pname] = {
            'costs': run_costs,
            'mean': mean, 'std': std, 'best': best, 'worst': worst
        }

    # ---- Final summary table ----
    print(f"\n\n{sep}")
    print(f"  BGA RESULTS  –  {N_RUNS} Independent Runs")
    print(sep)
    print(f"  {'Problem':<12} {'Mean':>10} {'Std':>10} {'Best':>8} {'Worst':>8}")
    print("  " + "-" * 53)
    for pname, r in all_results.items():
        print(f"  {pname:<12} {r['mean']:>10.2f} {r['std']:>10.2f} "
              f"{r['best']:>8d} {r['worst']:>8d}")

    # ---- Save results ----
    out_path = os.path.join(script_dir, 'results_bga.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(f"Standard BGA Results – {N_RUNS} runs\n")
        f.write(f"Parameters: POP_SIZE={POP_SIZE}  N_GEN={N_GEN}  "
                f"PC={PC}  PM={PM}  PENALTY={PENALTY}\n")
        f.write("=" * 65 + "\n\n")
        for pname, r in all_results.items():
            f.write(f"Problem: {pname}\n")
            f.write(f"  mean={r['mean']:.2f}  std={r['std']:.2f}"
                    f"  best={r['best']}  worst={r['worst']}\n")
            f.write(f"  all costs: {r['costs']}\n\n")

    print(f"\nResults saved to: {out_path}")

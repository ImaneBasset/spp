#!/usr/bin/env python3
"""
bga_solver2.py  –  Standard Binary Genetic Algorithm (SPP)
==========================================================

A clean, loop-based implementation that closely mirrors the
MATLAB tutorial code (BGA_full-2.m / SimpleGASetPartition.m).

Every GA operator is written with explicit Python loops so
the logic is easy to follow step by step.

To run:  python bga_solver2.py
"""

import random
import time
import os
import numpy as np


# ============================================================
# USER SETTINGS
# ============================================================

PROBLEM_FILES = [
    'data/sppnw41.txt',
    # 'data/sppnw42.txt',
    # 'data/sppnw43.txt',
]

N_RUNS   = 30
POP_SIZE = 100
N_GEN    = 500
PC       = 0.85
PM       = None     # auto → 1 / n_schedules
PENALTY  = None     # auto → max column cost


# ============================================================
# Data loading
# ============================================================

def prepare_data(filename):
    with open(filename, "r") as f:
        lines = f.readlines()

    n_flights   = int(lines[0].split()[0])
    n_schedules = int(lines[0].split()[1])

    cost       = np.zeros(n_schedules, dtype=int)
    rep_matrix = np.zeros((n_flights, n_schedules), dtype=int)

    for j in range(n_schedules):
        parts           = list(map(int, lines[j + 1].split()))
        cost[j]         = parts[0]
        num_covered     = parts[1]
        flights_covered = parts[2:]
        for fl in flights_covered:
            rep_matrix[fl - 1, j] = 1

    return n_flights, n_schedules, cost, rep_matrix


# ============================================================
# GA operator functions  (all loop-based, easy to read)
# ============================================================

def generate_population(n_schedules, pop_size):
    """Generate pop_size random binary individuals of length n_schedules."""
    population = []
    for _ in range(pop_size):
        individual = np.random.randint(0, 2, size=n_schedules)
        population.append(individual)
    return population


def cal_fitness(population, cost, rep_matrix, penalty):
    """
    Evaluate fitness for every individual.

    For each individual x:
        total_cost   = sum of costs of selected schedules
        coverage[i]  = how many selected schedules cover flight i
        violation    = sum over all flights of (coverage[i] - 1)^2
        fitness      = total_cost  +  penalty * violation

    A perfectly feasible solution has violation = 0.
    """
    n_flights   = rep_matrix.shape[0]
    n_schedules = rep_matrix.shape[1]
    fitness_list = []

    for ind in population:
        # cost of selected schedules
        total_cost = 0
        for j in range(n_schedules):
            if ind[j] == 1:
                total_cost += cost[j]

        # coverage: how many times each flight is covered
        coverage = [0] * n_flights
        for j in range(n_schedules):
            if ind[j] == 1:
                for i in range(n_flights):
                    if rep_matrix[i, j] == 1:
                        coverage[i] += 1

        # squared penalty: (coverage - 1)^2 per flight
        violation = 0
        for i in range(n_flights):
            violation += (coverage[i] - 1) ** 2

        fitness_list.append(total_cost + penalty * violation)

    return fitness_list


def truncation_select(population, fitness, rate=0.3):
    """
    Truncation selection: sort by fitness, return the top `rate` fraction.
    """
    paired = list(zip(fitness, population))
    paired.sort(key=lambda x: x[0])
    n_parents = max(2, int(len(population) * rate))
    parents = [ind for _, ind in paired[:n_parents]]
    return parents


def one_point_crossover(parent1, parent2, pc):
    """
    1-point crossover with probability pc.
    Pick a random cut point, swap everything after it.
    """
    if random.random() > pc:
        return parent1.copy(), parent2.copy()

    n = len(parent1)
    cut = random.randint(1, n - 1)

    child1 = np.empty(n, dtype=parent1.dtype)
    child2 = np.empty(n, dtype=parent2.dtype)

    for j in range(n):
        if j < cut:
            child1[j] = parent1[j]
            child2[j] = parent2[j]
        else:
            child1[j] = parent2[j]
            child2[j] = parent1[j]

    return child1, child2


def bit_flip_mutate(individual, pm):
    """
    Bit-flip mutation: independently flip each bit with probability pm.
    """
    mutant = individual.copy()
    for j in range(len(mutant)):
        if random.random() < pm:
            mutant[j] = 1 - mutant[j]
    return mutant


# ============================================================
# Standard BGA
# ============================================================

def standard_bga(n_flights, n_schedules, cost, rep_matrix,
                 pop_size=100, n_gen=500, pc=0.85, pm=None, penalty=None):
    """
    Standard Binary GA following the generic EA pseudocode:

        Generate initial population
        Evaluate fitness
        repeat
            Select parents             (truncation – top 30%)
            Recombine parents          (1-point crossover, prob pc)
            Mutate children            (bit-flip, pm = 1/n per bit)
            Evaluate fitness of children
            Replace population         (mu+lambda: combine, keep best)
        until max generations reached
        Output best individual
    """
    if pm      is None: pm      = 1.0 / n_schedules
    if penalty is None: penalty = float(np.max(cost))

    # STEP 1 – Generate initial population (random binary strings)
    population = generate_population(n_schedules, pop_size)

    # STEP 2 – Evaluate fitness of initial population
    fitness = cal_fitness(population, cost, rep_matrix, penalty)

    # STEP 3 – Evolution loop
    for gen in range(n_gen):

        # 3a – Select parents (truncation: top 30%)
        parents = truncation_select(population, fitness, rate=0.3)

        # 3b – Recombine parents to produce children (1-point crossover)
        children = []
        while len(children) < pop_size:
            idx1, idx2 = random.sample(range(len(parents)), 2)
            c1, c2 = one_point_crossover(parents[idx1], parents[idx2], pc)
            children.append(c1)
            if len(children) < pop_size:
                children.append(c2)

        # 3c – Mutate children
        children = [bit_flip_mutate(c, pm) for c in children]

        # 3d – Evaluate fitness of children
        child_fitness = cal_fitness(children, cost, rep_matrix, penalty)

        # 3e – Replace: combine old + children, keep best pop_size
        combined_pop     = population + children
        combined_fitness = fitness + child_fitness

        paired = list(zip(combined_fitness, combined_pop))
        paired.sort(key=lambda x: x[0])

        fitness    = [f for f, _ in paired[:pop_size]]
        population = [ind for _, ind in paired[:pop_size]]

    # OUTPUT – best individual (index 0 after sorting)
    best_x    = population[0]
    best_cost = sum(cost[j] for j in range(n_schedules) if best_x[j] == 1)
    return best_x, int(best_cost)


# ============================================================
# Main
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
                                       pop_size=POP_SIZE, n_gen=N_GEN,
                                       pc=PC, pm=PM, penalty=PENALTY)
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

    # Summary table
    print(f"\n\n{sep}")
    print(f"  BGA RESULTS  –  {N_RUNS} Independent Runs")
    print(sep)
    print(f"  {'Problem':<12} {'Mean':>10} {'Std':>10} {'Best':>8} {'Worst':>8}")
    print("  " + "-" * 53)
    for pname, r in all_results.items():
        print(f"  {pname:<12} {r['mean']:>10.2f} {r['std']:>10.2f} "
              f"{r['best']:>8d} {r['worst']:>8d}")

    # Save results
    out_path = os.path.join(script_dir, 'results_bga2.txt')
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

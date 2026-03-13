import math
import random
import time
import os
import pathlib

import numpy as np

PROBLEM_FILES = [
    'data/sppnw41.txt',
    'data/sppnw42.txt',
    'data/sppnw43.txt',
]

N_RUNS = 30
T0 = 20000
ALPHA = 0.999995
MAX_ITER = 10000
PENALTY = 10000

#Extract the data from the file
def prepare_data(filename: str):
   
    with open(filename, "r") as f:
        lines = f.readlines()

    # Number of flights and schedules
    n_flights, n_schedules = int(lines[0].split()[0]), int(lines[0].split()[1])
    cost       = np.zeros(n_schedules, dtype=int)
    representation_matrix = np.zeros((n_flights, n_schedules), dtype=int)

    for j in range(n_schedules):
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

    return n_flights, n_schedules, cost, representation_matrix
#Test
#data = prepare_data('data/sppnw41.txt')
#nflights, nschedules, cost, representation_matrix = data
# print(data)
#print("number of flights:", n_flights)
#print("number of schedules:", n_schedules)
#print("cost:", cost)
#print("representation matrix:", representation_matrix)

def flights_covered_by_schedule(representation_matrix, n_schedules):
    #For each schedule j, return the list of flights it covers 
    return [list(np.where(representation_matrix[:, j] == 1)[0]) for j in range(n_schedules)]

def schedules_covering_flight(representation_matrix, n_flights):
    #For each flight i, return the list of schedules that cover it.
    return [list(np.where(representation_matrix[i, :] == 1)[0]) for i in range(n_flights)]


def initial_solution(n_flights, n_schedules, flights_covered_by_schedule, schedules_covering_flight):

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

            # Schedules that cover flight i without touching any already covered flights
            safe = [j for j in schedules_covering_flight[i] if all(f not in covered for f in flights_covered_by_schedule[j])]

            if safe:
                j = random.choice(safe)
                x[j] = 1
                for f in flights_covered_by_schedule[j]:
                    covered.add(f)
            else:
                # No safe schedule for this flight
                stuck = True
                break

        if not stuck:
            break   
    return x
#Test
#flights, schedules, cost, representation_matrix = prepare_data('data/sppnw41.txt')
#flights_covered_by_schedule = flights_covered_by_schedule(representation_matrix, schedules)
#schedules_covering_flight = schedules_covering_flight(representation_matrix, flights)
#x = initial_solution(flights, schedules, flights_covered_by_schedule, schedules_covering_flight)
#print("initial solution:", x)

def simulated_annealing(n_flights, n_schedules, cost, representation_matrix, T0 = None, alpha= None, max_iter = 2_000_000, penalty= None):

    flights_in_schedule   = flights_covered_by_schedule(representation_matrix, n_schedules)
    schedules_for_flight = schedules_covering_flight(representation_matrix, n_flights)

    x   = initial_solution(n_flights, n_schedules, flights_in_schedule, schedules_for_flight)
    #'print('initial solution:', x)
    cov = [0] * n_flights
    for j in range(n_schedules):
        if x[j]:
            for i in flights_in_schedule[j]:
                cov[i] += 1
    obj  = sum(int(cost[j]) for j in range(n_schedules) if x[j])
    viol = sum(abs(cov[i] - 1) for i in range(n_flights))
    f    = obj + penalty * viol

    best_x   = x[:] if viol == 0 else None
    best_obj = obj  if viol == 0 else float('inf')

    T = T0

    for _ in range(max_iter):
        uncovered = [i for i in range(n_flights) if cov[i] == 0]
        overcovered = [i for i in range(n_flights) if cov[i] > 1]

        if uncovered:
            # Pick a random uncovered flight and flip on one of its schedules
            i = random.choice(uncovered)
            j = random.choice(schedules_for_flight[i])
        elif overcovered:
            # Pick a random overcovered flight and flip off one of its active schedules
            i = random.choice(overcovered)
            cand = [j for j in schedules_for_flight[i] if x[j] == 1]
            j = cand[random.randint(0, len(cand) - 1)] if cand else random.randint(0, n_schedules - 1)
        else:
            # Feasible — random flip for exploration
            active = [j for j in range(n_schedules) if x[j] == 1]
            #j = random.randint(0, n_schedules - 1)
            j = random.choice(active)

        # Change in fitness for flipping schedule j on/off
        if x[j] == 0:
            d_obj  = int(cost[j])
            d_viol = sum(abs(cov[i] + 1 - 1) - abs(cov[i] - 1) for i in flights_in_schedule[j])
        else:
            d_obj  = -int(cost[j])
            d_viol = sum(abs(cov[i] - 1 - 1) - abs(cov[i] - 1) for i in flights_in_schedule[j])

        #Delta fitness
        d_f = d_obj + penalty * d_viol
        #print('neighbour objective:', obj + d_obj,'neighbour violation:', viol + d_viol)

        # Metropolis: always accept improvements, sometimes accept worse moves
        if d_f <= 0 or (T > 1e-12 and random.random() < math.exp(-d_f / T)):
            #update current solution
            if x[j] == 0:
                x[j] = 1
                for i in flights_in_schedule[j]: cov[i] += 1
            else:
                x[j] = 0
                for i in flights_in_schedule[j]: cov[i] -= 1

            obj  += d_obj
            viol += d_viol
            new_f     = obj + penalty * viol

            if viol == 0 and obj < best_obj:
                best_obj = obj
                best_x   = x[:]

        T *= alpha #cool down

    result = np.array(best_x, dtype=np.int8) if best_x is not None else np.array(x, dtype=np.int8)
    return result, int(np.dot(cost, result))

#Testing
if __name__ == '__main__':
    sep = '=' * 65
    all_results = {}

    for filepath in PROBLEM_FILES:

        n_flights, n_schedules, cost, representation_matrix = prepare_data(filepath)

        print("\n",sep)
        print(f"  Problem : {filepath}   (flights={n_flights}, schedules={n_schedules}, max_cost={int(np.max(cost))})")
        print(sep)
        print(f"  Running SA {N_RUNS} independent runs: ")
        print()

        costs = []
        for run in range(N_RUNS):
            random.seed(run * 23)
            np.random.seed(run * 23)

            t0 = time.time()
            solution, total_cost = simulated_annealing(
                n_flights, n_schedules, cost, representation_matrix,
                T0       = T0,
                alpha    = ALPHA,
                max_iter = MAX_ITER,
                penalty  = PENALTY,
            )
            elapsed = time.time() - t0

            cov = representation_matrix @ solution
            exactly_once = int(np.sum(cov == 1))
            selected = [int(j) for j in np.where(solution == 1)[0]]
            costs.append(total_cost)
            print(f"    run {run+1:2d}: cost = {total_cost:>8,}  exact coverage = {exactly_once}/{n_flights}  ({elapsed:.1f}s)  schedules = {selected}")

        costs_arr        = np.array(costs)
        mean, std        = costs_arr.mean(), costs_arr.std()
        best, worst      = int(costs_arr.min()), int(costs_arr.max())

        print(f"\n  Summary: mean={mean:.2f}  std={std:.2f} best={best}  worst={worst}")

        all_results[filepath] = {'costs': costs,'mean': mean, 'std': std, 'best': best, 'worst': worst}

    for filepath, r in all_results.items():
        print(f"  {filepath:<12} {r['mean']:>10.2f} {r['std']:>10.2f} "
              f"{r['best']:>8d} {r['worst']:>8d}")

    out_path = pathlib.Path('results/sa/results_sa.txt')
    with open(out_path, 'a', encoding='utf-8') as f:
        f.write(f"Simulated Annealing Results – {N_RUNS} runs\n")
        f.write(f"Parameters: T0={T0}  ALPHA={ALPHA}  MAX_ITER={MAX_ITER}  PENALTY={PENALTY}\n")
        f.write("=" * 65 + "\n\n")
        for filepath, r in all_results.items():
            f.write(f"Problem: {filepath}\n")
            f.write(f"  mean={r['mean']:.2f}  std={r['std']:.2f}"
                    f"  best={r['best']}  worst={r['worst']}\n")
            f.write(f"  all costs: {r['costs']}\n\n")

    print(f"\nResults saved to: {out_path}")

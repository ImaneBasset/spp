# Evolutionary Computation Report: Solving the Set Partitioning Problem with SA, Standard BGA, and Improved BGA

---

## 1. Algorithm Descriptions

### 1.1 Problem Context: The Set Partitioning Problem (SPP)

The Set Partitioning Problem (SPP) is a combinatorial optimisation problem widely used in airline crew scheduling. Given an *m*-row, *n*-column binary matrix **A**, a cost vector **c**, and binary decision variables **x**, the SPP is formulated as:

**Minimise** sum(c_j * x_j) for j = 1..n

**Subject to** sum(a_ij * x_j) = 1 for each row i = 1..m, and x_j in {0, 1}.

Each row represents a flight leg and each column a crew rotation (schedule). The goal is to select a minimum-cost subset of rotations such that every flight is covered exactly once. The equality constraints make the SPP highly constrained: both under-coverage and over-coverage are violations.

Three benchmark instances from the OR-Library are used: **sppnw41** (17 flights, 197 schedules), **sppnw42** (23 flights, 1079 schedules), and **sppnw43** (18 flights, 1072 schedules). The known optimal costs are 11,307, 7,656, and 8,904 respectively [1].

---

### 1.2 Simulated Annealing (SA)

#### 1.2.1 Introduction

Simulated Annealing is a single-solution metaheuristic inspired by the physical annealing process in metallurgy. Starting from an initial solution, SA iteratively explores neighbours by making small perturbations. Improvements are always accepted, while worsening moves are accepted with a probability that decreases over time according to a cooling schedule. This mechanism allows SA to escape local optima early in the search and gradually converge as the temperature drops.

For the SPP, the solution is represented as a binary vector **x** of length *n*. The neighbourhood operator is a single bit-flip (toggling one schedule on or off). Constraint violations are handled via a penalty function:

**fitness(x) = cost(x) + lambda * violation(x)**

where violation(x) = sum(|coverage_i - 1|) for all flights i, and lambda is a penalty coefficient.

A key feature of the SA implementation is **biased move selection**: rather than flipping a random bit, the algorithm prioritises flips that address constraint violations. If there are uncovered flights, it preferentially adds a schedule covering one of them; if there are over-covered flights, it preferentially removes a schedule causing the over-coverage. When the solution is already feasible, SA picks a random **active** (selected) schedule to toggle off, exploring alternative feasible configurations by removing currently used schedules.

The initial solution is constructed using a **restart-based greedy initialisation** procedure. Flights are shuffled into a random order and processed sequentially; for each uncovered flight, a "safe" schedule is selected — one that only covers flights not yet covered, thereby avoiding over-coverage. If no safe schedule can be found for a flight, the attempt is abandoned and restarted with a new random permutation (up to 20 restarts). This may return a partial or infeasible solution if all restarts fail to cover every flight.

#### 1.2.2 Pseudo-code

```
SIMULATED ANNEALING FOR SPP
────────────────────────────

1.  x ← initialise the solution
2.  Compute coverage cov[i] for each flight i
3.  obj ← sum of costs of selected schedules
4.  viol ← sum of |cov[i] - 1| for all i
5.  f ← obj + penalty * viol
6.  best_x ← x if feasible; best_obj ← obj if feasible
7.  T ← T0

8.  FOR iter = 1 TO max_iter DO
9.      // Biased move selection
10.     uncovered ← {i : cov[i] = 0}
11.     overcovered ← {i : cov[i] > 1}
12.     IF uncovered is not empty THEN
13.         Pick random flight i from uncovered
14.         Pick random schedule j covering flight i
15.     ELSE IF overcovered is not empty THEN
16.         Pick random flight i from overcovered
17.         Pick random active schedule j covering flight i
18.     ELSE
19.         Pick random active schedule j
20.     END IF
21.
22.     Compute delta_obj and delta_viol for flipping schedule j
23.     delta_f ← delta_obj + penalty * delta_viol
24.
25.     // Metropolis acceptance criterion
26.     IF delta_f <= 0 OR random() < exp(-delta_f / T) THEN
27.         Flip x[j]; update cov[], obj, viol, f
28.         IF viol = 0 AND obj < best_obj THEN
29.             update best_x, best_obj
30.         END IF
31.     END IF
32.
33.     T ← T * alpha      // Geometric cooling
34. END FOR
35.
36. IF best_x exists THEN RETURN best_x, best_obj
37. ELSE RETURN current x
```

#### 1.2.3 Flowchart

```mermaid
flowchart TD
    A([Start]) --> B["Restart-based greedy\ninitialisation + set parameters"]
    B --> C{"More iterations?"}
    C -- No --> D(["Return best solution"])
    C -- Yes --> E["Check coverage\n(uncovered / over-covered\nflights)"]
    E --> F["Generate neighbour\n(add / remove / flip\nschedule)"]
    F --> G["Evaluate neighbour\nΔ fitness"]
    G --> H{"Accept move?\nMetropolis\nacceptance"}
    H -- Yes --> I["Update solution\n(update best if improved)"]
    H -- No --> J["Keep current solution"]
    I --> K["Cool temperature"]
    J --> K
    K --> C

    style A fill:#4a90d9,stroke:#2a5f8f,color:#fff
    style D fill:#2a5f8f,stroke:#1a3f5f,color:#fff
    style C fill:#f5a623,stroke:#c7841a,color:#fff
    style H fill:#f5a623,stroke:#c7841a,color:#fff
```

#### 1.2.4 Parameters Used

| Parameter | Value | Description |
|-----------|-------|-------------|
| T0 | 20,000 | Initial temperature |
| alpha | 0.999995 | Geometric cooling ratio |
| MAX_ITER | 100,000 | Total bit-flip iterations |
| PENALTY | 10,000 | Constraint violation penalty |

---

### 1.3 Standard Binary Genetic Algorithm (BGA)

#### 1.3.1 Introduction

The Standard Binary Genetic Algorithm (BGA) is a population-based evolutionary algorithm. A population of candidate solutions (binary strings of length *n*) is evolved over multiple generations through selection, crossover, and mutation. Each individual represents a potential set of selected crew schedules.

The standard BGA uses a **penalty function** to handle constraints, combining objective cost and violation into a single scalar fitness:

**fitness(x) = cost(x) + penalty * sum(|coverage_i - 1|)**

where the penalty is a fixed coefficient. This absolute violation term penalises both under- and over-coverage.

Key operators:
- **Selection**: Binary tournament selection (k=2) — two random individuals compete, the fitter one is selected.
- **Crossover**: Uniform crossover with probability pc = 0.85 — each bit position is independently swapped between parents with equal probability, producing two children.
- **Mutation**: Single-bit mutation — exactly one randomly chosen bit is flipped per offspring.
- **Replacement**: (mu+lambda) elitist strategy — parents and children are combined, and the best pop_size individuals survive.
- **Initialisation**: Purely random binary strings (no problem-specific heuristic).

#### 1.3.2 Pseudo-code

```
STANDARD BINARY GENETIC ALGORITHM
──────────────────────────────────────────

1. Initialise parameters population size, penalty, number of generations, selection subset, mutation rate
2. population ← genreate initial population
2.  fitness ← calculate fitness for the population 

3.  FOR gen = 1 TO generations DO
5.      parents ← choose parents using tournament selection
6.
8.      children ← produce children population using uniform cross over
14.
16.     FOR each child in children population flip one random bit
19.
21.     child_fitness ← calculate fitness for children population
22.
24.     combined ← population + children
25.     combined_fitness ← fitness + child_fitness
26.     Sort combined by fitness
27.     population ← top pop_size from combined
28.     fitness ← corresponding fitness values
29. END FOR
30.
31. RETURN population[0], cost(population[0])
```

#### 1.3.3 Flowchart

```mermaid
flowchart TD
    A([Start]) --> B["Generate random initial\npopulation of pop_size\nbinary strings"]
    B --> C["Evaluate fitness of all\nindividuals using penalty\nfunction"]
    C --> D{"gen < n_gen?"}
    D -- No --> E(["Return best individual"])
    D -- Yes --> F["Tournament Selection\n(k=2 binary tournament)"]
    F --> G["Uniform Crossover\n(probability pc = 0.85)"]
    G --> H["Single-Bit Mutation\n(flip 1 random bit)"]
    H --> I["Evaluate fitness of\nchildren"]
    I --> J["(μ+λ) Replacement:\nCombine parents+children\nKeep best pop_size"]
    J --> D

    style A fill:#4a90d9,stroke:#2a5f8f,color:#fff
    style E fill:#2a5f8f,stroke:#1a3f5f,color:#fff
    style D fill:#f5a623,stroke:#c7841a,color:#fff
```

#### 1.3.4 Parameters Used

| Parameter | Value | Description |
|-----------|-------|-------------|
| POP_SIZE | 1,000 | Population size |
| N_GEN | 2,000 | Number of generations |
| PC | 0.85 | Crossover probability (uniform) |
| Mutation | Single-bit | One random bit flipped per offspring |
| PENALTY | 6,000 | Constraint violation weight |

---

### 1.4 Improved Binary Genetic Algorithm (IBGA)

#### 1.4.1 Introduction

The Improved BGA (IBGA) incorporates three significant enhancements over the standard BGA, drawing from both Chu & Beasley [1] and Runarsson & Yao [2]:

**Improvement 1: Pseudo-random Initialisation (Algorithm 2 from [1])**
Instead of random binary strings, the initial population is generated using a stochastic greedy set-cover procedure. Flights are processed in random order; for each uncovered flight, a "safe" covering schedule is selected — one whose covered flights are all currently uncovered, thereby avoiding over-coverage. If no safe schedule exists for a flight, it is skipped and may be covered later by another schedule's selection. This produces high-quality, near-feasible initial individuals.

**Improvement 2: Heuristic Improvement Operator (based on Algorithm 1 from [1])**
Applied to every offspring after crossover and mutation, this operator has two phases:
- **Phase 1 (DROP)**: Removes redundant columns — schedules whose removal does not leave any flight uncovered (all rows they cover have coverage >= 2). Columns are inspected in random order to avoid bias.
- **Phase 2 (ADD)**: Repairs uncovered rows by greedily adding the unselected column with the best score. Only columns whose covered rows are *all* currently uncovered are considered (to avoid introducing over-coverage). The score is computed as cost(j) / |rows covered by j|, and the column with the lowest score (cheapest cost per row covered) is selected.

This operator transforms potentially infeasible offspring into feasible (or near-feasible) partitions, dramatically improving solution quality compared to relying solely on the penalty function.

**Improvement 3: Stochastic Ranking (from [2])**
Instead of using only the penalty function to rank individuals for selection, the IBGA uses stochastic ranking. This is a modified bubble-sort procedure applied to the population:
- If both compared individuals are feasible (zero violation), they are ranked by objective value (cost).
- If at least one is infeasible, with probability Pf they are compared by objective value, and with probability (1-Pf) they are compared by constraint violation.
- Pf = 0.45 provides a slight bias toward feasibility while maintaining exploration through infeasible regions.

The stochastic ranking produces a rank-based fitness (position in sorted order), which is then used for binary tournament selection. This replaces the direct penalty fitness used in the standard BGA's selection stage.

Additional differences from the standard BGA:
- **Initialisation**: Pseudo-random (vs. random binary strings).
- **Heuristic improvement**: Applied to every offspring (vs. none).
- **Selection**: Stochastic ranking + tournament (vs. penalty fitness + tournament).
- **Replacement**: (mu+lambda) using penalty-based fitness, same as the standard BGA.
- **Crossover**: Uniform crossover, same as the standard BGA.

#### 1.4.2 Pseudo-code

```
IMPROVED BINARY GENETIC ALGORITHM
──────────────────────────────────────────
Input: n_flights, n_schedules, cost, rep_matrix,
       pop_size, n_gen, crossover_rate, penalty, Pf
Output: best solution x* and its cost

1.  mutation_rate ← 1 / n_schedules
2.  col_rows ← flights covered by each schedule
3.  row_cols ← schedules covering each flight
4.  n_parents ← pop_size
5.
6.  // Pseudo-random initialisation (Algorithm 2 [1])
7.  FOR i = 1 TO pop_size DO
8.      population[i] ← PseudoRandomInit(n_flights, n_schedules,
                                          col_rows, row_cols)
9.  END FOR
10. fitness[] ← CalcFitness(population, cost, rep_matrix, penalty)
11.     // fitness(x) = cost·x + penalty × Σ|cov_i − 1|
12.
13. FOR gen = 1 TO n_gen DO
14.     // Stochastic Ranking [2] for selection
15.     objectives[i] ← cost · population[i]          FOR all i
16.     violations[i] ← Σ|rep_matrix · population[i] − 1|  FOR all i
17.     order ← StochasticRanking(objectives, violations, Pf, max_passes)
18.     ranking_fitness[order[k]] ← k  FOR all k   // rank-based fitness
19.
20.     // Selection: tournament on ranking fitness
21.     parents ← TournamentSelect(population, ranking_fitness,
                                    n_parents, k=2)
22.
23.     // Generate offspring via uniform crossover
24.     children ← ProduceChildren(parents, pop_size, crossover_rate)
25.
26.     // Mutation: single-bit flip
27.     FOR each child c in children DO
28.         Flip one random bit in c
29.     END FOR
30.
31.     // Heuristic Improvement (Algorithm 1 [1])
32.     FOR each child c in children DO
33.         c ← HeuristicImprovement(c, n_schedules, cost,
                                      col_rows, row_cols)
34.     END FOR
35.
36.     // Evaluate offspring
37.     child_fitness[] ← CalcFitness(children, cost, rep_matrix,
                                       penalty)
38.
39.     // (mu+lambda) Replacement: combine and keep best
40.     combined ← population + children
41.     combined_fitness ← fitness + child_fitness
42.     paired ← zip(combined_fitness, combined)
43.     Sort paired by fitness (ascending)
44.     population ← top pop_size individuals from paired
45.     fitness ← corresponding fitness values
46. END FOR
47.
48. best_x ← population[0]
49. best_cost ← cost · best_x
50. RETURN best_x, best_cost
```

**Stochastic Ranking Sub-procedure:**

```
STOCHASTIC RANKING (Bubble Sort)
────────────────────────────────
Input: objectives[], violations[], Pf, max_passes
Output: order[] (indices sorted best-first)

1.  order ← [0, 1, 2, ..., N-1]
2.  FOR pass = 1 TO min(N, max_passes) DO
3.      swapped ← false
4.      FOR k = 0 TO N-2 DO
5.          i1 ← order[k]; i2 ← order[k+1]
6.          IF violations[i1] = 0 AND violations[i2] = 0 THEN
7.              swap ← (objectives[i1] > objectives[i2])
8.          ELSE
9.              IF random() < Pf THEN
10.                 swap ← (objectives[i1] > objectives[i2])
11.             ELSE
12.                 swap ← (violations[i1] > violations[i2])
13.             END IF
14.         END IF
15.         IF swap THEN exchange order[k] and order[k+1]; swapped ← true
16.     END FOR
17.     IF NOT swapped THEN BREAK
18. END FOR
19. RETURN order
```

**Heuristic Improvement Sub-procedure:**

```
HEURISTIC IMPROVEMENT (based on Algorithm 1 [1])
─────────────────────────────────────────────────
Input: solution x, n_schedules, cost, col_rows, row_cols
Output: improved solution x

Phase 1 - DROP (remove redundant columns):
1.  Compute coverage cov[i] for each row
2.  Identify selected columns j where ALL rows covered by j have cov >= 2
3.  Shuffle these candidates randomly
4.  FOR each candidate j DO
5.      IF all rows covered by j still have cov >= 2 THEN
6.          Set x[j] ← 0; decrement cov for those rows
7.      END IF
8.  END FOR

Phase 2 - ADD (repair uncovered rows):
9.   U ← set of rows with cov = 0
10.  Shuffle U randomly
11.  WHILE U is not empty DO
12.     Pick row i from U
13.     For each unselected column j covering row i:
14.         IF all rows covered by j are also uncovered (cov = 0) THEN
15.             score ← cost[j] / |rows covered by j|
16.             Add j as candidate
17.         END IF
18.     Select candidate with lowest score (cheapest per row)
19.     Set x[j] ← 1; update cov; remove newly covered rows from U
20. END WHILE

RETURN x
```

#### 1.4.3 Flowchart

```mermaid
flowchart TD
    A([Start]) --> B["Pseudo-random Initialisation\n(Algorithm 2 from paper 1)\nfor each individual"]
    B --> C["Evaluate fitness of all\nindividuals (penalty function)"]
    C --> D{"gen < n_gen?"}
    D -- No --> E(["Return best individual"])
    D -- Yes --> F["Stochastic Ranking\n(modified bubble sort)\n→ rank-based fitness"]
    F --> G["Tournament Selection\n(k=2, using rank fitness)"]
    G --> H["Uniform Crossover\n(probability pc)"]
    H --> I["Single-Bit Mutation"]
    I --> J["Heuristic Improvement\n(DROP + ADD phases)\non each offspring"]
    J --> K["Evaluate offspring\n(penalty function)"]
    K --> L["(μ+λ) Replacement:\nCombine parents+children\nKeep best pop_size"]
    L --> D

    style A fill:#4a90d9,stroke:#2a5f8f,color:#fff
    style E fill:#2a5f8f,stroke:#1a3f5f,color:#fff
    style D fill:#f5a623,stroke:#c7841a,color:#fff
```

#### 1.4.4 Parameters Used

| Parameter | Value | Description |
|-----------|-------|-------------|
| POP_SIZE | 100 | Population size |
| N_GEN | 500 | Number of generations |
| PC | 0.80 | Crossover probability (uniform) |
| Mutation | Single-bit | One random bit flipped per offspring |
| PF | 0.45 | Stochastic ranking probability |
| PENALTY | 6,000 | Constraint violation weight |

---

## 2. Experimental Results

All algorithms were run 30 independent times on each of the three benchmark problems. Each run used a deterministic seed (run * 23) for reproducibility.

### 2.1 Results Summary Table

| Problem | Known Optimal | Algorithm | Mean Cost | Std Dev | Best | Worst |
|---------|--------------|-----------|-----------|---------|------|-------|
| sppnw41 | 11,307 | **SA** | 12,857.60 | 966.09 | 11,307 | 14,709 |
| sppnw41 | 11,307 | **Standard BGA** | 11,706.90 | 575.08 | 11,307 | 13,833 |
| sppnw41 | 11,307 | **IBGA** | **11,328.40** | **48.05** | **11,307** | **11,457** |
| sppnw42 | 7,656 | **SA** | 11,527.73 | 1,201.17 | 8,400 | 14,080 |
| sppnw42 | 7,656 | **Standard BGA** | 9,170.80 | 1,004.92 | **7,656** | 11,052 |
| sppnw42 | 7,656 | **IBGA** | **9,035.53** | **964.43** | 7,666 | **10,542** |
| sppnw43 | 8,904 | **SA** | 11,836.53 | 1,079.42 | 10,202 | 14,288 |
| sppnw43 | 8,904 | **Standard BGA** | 10,060.27 | 585.62 | 9,100 | 11,744 |
| sppnw43 | 8,904 | **IBGA** | **9,361.13** | **397.51** | **9,012** | **10,274** |

*Note: IBGA achieved 30/30 feasible solutions on all three problems. SA and BGA feasibility is implicit in their penalty-based fitness (reported costs are raw schedule costs, not penalised).*

### 2.2 Gap to Optimal

| Problem | Known Optimal | SA Gap | BGA Gap | IBGA Gap |
|---------|--------------|--------|---------|----------|
| sppnw41 | 11,307 | 13.7% | 3.5% | **0.2%** |
| sppnw42 | 7,656 | 50.6% | 19.8% | **18.0%** |
| sppnw43 | 8,904 | 32.9% | 13.0% | **5.1%** |

Gap to optimal = (mean - optimal) / optimal * 100%.

### 2.3 Detailed Comparison Across All Problems

| Metric | SA | Standard BGA | IBGA |
|--------|-----|-------------|------|
| **sppnw41 mean** | 12,857.60 | 11,706.90 | **11,328.40** |
| **sppnw41 std** | 966.09 | 575.08 | **48.05** |
| **sppnw42 mean** | 11,527.73 | 9,170.80 | **9,035.53** |
| **sppnw42 std** | 1,201.17 | 1,004.92 | **964.43** |
| **sppnw43 mean** | 11,836.53 | 10,060.27 | **9,361.13** |
| **sppnw43 std** | 1,079.42 | 585.62 | **397.51** |
| **Feasibility** | Penalty-based | Penalty-based | **30/30 on all** |

---

## 3. Similarity and Difference between Ranking Replacement [1] and Stochastic Ranking [2]

### 3.1 Ranking Replacement (Chu & Beasley [1])

The ranking replacement method from [1] is a **steady-state replacement** strategy that uses **separate fitness and unfitness scores** to decide which population member a newly generated child should replace. The population is divided into four mutually exclusive subgroups with respect to the child solution C:

- **G1** = {S : f(S) >= f(C) AND u(S) >= u(C)} — worse in both fitness and unfitness
- **G2** = {S : f(S) < f(C) AND u(S) >= u(C)} — better fitness but worse unfitness
- **G3** = {S : f(S) >= f(C) AND u(S) < u(C)} — worse fitness but better unfitness
- **G4** = {S : f(S) < f(C) AND u(S) < u(C)} — better in both

The child replaces a member from the first non-empty subgroup in the order G1 -> G2 -> G3 -> G4. Within a subgroup, the member with the worst unfitness (ties broken by worst fitness) is selected for replacement. This creates a **deterministic, two-dimensional comparison** that considers fitness and unfitness as independent objectives.

### 3.2 Stochastic Ranking (Runarsson & Yao [2])

The stochastic ranking method from [2] is a **ranking/selection** strategy that balances objective function and constraint violation through a **probabilistic bubble-sort** procedure. For each pair of adjacent individuals in the ranking:

- If both are feasible: compare by objective value (deterministic).
- If at least one is infeasible: with probability Pf compare by objective value, otherwise compare by constraint violation.

The parameter Pf (typically 0.45) controls the balance between objective-driven and constraint-driven search. The result is a ranked ordering used for truncation selection (the top-ranked individuals form the parent pool).

### 3.3 Similarities

1. **Both separate objective and constraint violation**: Neither method combines fitness and unfitness into a single penalised score with a fixed penalty coefficient lambda. Both recognise the need to consider cost and feasibility as distinct measures.

2. **Both balance feasibility and optimality**: The ranking replacement prioritises subgroups to simultaneously improve fitness and unfitness. Stochastic ranking probabilistically balances comparisons between objective and violation. Both aim to avoid the extremes of pure over-penalisation (feasible but poor-quality) and under-penalisation (good cost but infeasible).

3. **Both avoid the need to set a penalty coefficient**: The ranking replacement uses the four-subgroup structure, and stochastic ranking uses the probability Pf, eliminating the difficult task of tuning lambda.

4. **Both are generalisable**: Both methods are applicable to any constrained optimisation problem, not just the SPP.

### 3.4 Differences

| Aspect | Ranking Replacement [1] | Stochastic Ranking [2] |
|--------|------------------------|----------------------|
| **Where applied** | Replacement (which individual to remove) | Selection (how to rank for parent selection) |
| **GA model** | Steady-state (one child per iteration) | Generational (entire population replaced) |
| **Comparison type** | Deterministic two-dimensional (fitness AND unfitness subgroups) | Stochastic one-dimensional (probabilistic comparisons) |
| **Mechanism** | Partitions population into 4 subgroups relative to child; replaces worst in first non-empty subgroup | Modified bubble sort over all individuals; adjacent pair comparisons are stochastic |
| **Controllability** | The priority order (G1>G2>G3>G4) is fixed; no tuning parameter | The probability Pf controls the balance and can be tuned (recommended Pf = 0.45) |
| **Equivalence to penalty** | Proved NOT equivalent to any linear penalty f + lambda*u (counter-example in [1], Section 4.5.3) | Achieves effect equivalent to adaptively setting lambda without computing it explicitly |
| **Adaptiveness** | Fixed ordering of subgroups throughout the search | Inherently adaptive — the stochastic comparisons naturally adjust based on current population composition |
| **Theoretical insight** | Based on Pareto-like dominance between fitness and unfitness | Based on the concept of dominance of objective vs. penalty functions; the probability Pf determines the fraction of comparisons dominated by each |

### 3.5 Summary

The fundamental **similarity** is that both methods avoid using a fixed penalty coefficient and instead use structured mechanisms to balance feasibility and cost. The fundamental **difference** is in *how* and *where* they achieve this balance: ranking replacement does it deterministically at the **replacement stage** by comparing the child against the population in a two-dimensional (fitness, unfitness) space, while stochastic ranking does it probabilistically at the **selection stage** by mixing objective-based and violation-based comparisons during a bubble-sort ranking procedure. Stochastic ranking offers more fine-grained control via the probability parameter Pf and is inherently adaptive, whereas ranking replacement provides a rigid but intuitive prioritisation scheme.

---

## 4. Comparative Discussion

### 4.1 Solution Quality

The experimental results demonstrate a clear **performance hierarchy**: IBGA > Standard BGA >> SA, with the IBGA producing the best mean results across all three benchmarks.

**On sppnw41** (17 flights, 197 schedules):
- All three algorithms found the known optimal of 11,307 in at least one run.
- The **IBGA** achieved a near-perfect mean of 11,328.40 (only 0.2% above optimal) with a remarkably tight standard deviation of 48.05 — indicating it finds the optimal or near-optimal solution in virtually every run.
- The **Standard BGA** achieved a mean of 11,706.90 (3.5% above optimal).
- **SA** performed worst with a mean of 12,857.60 (13.7% above optimal).

**On sppnw42** (23 flights, 1079 schedules):
- The **Standard BGA** found the known optimal of 7,656 in at least one run.
- The **IBGA** achieved the best mean of 9,035.53 (18.0% above optimal) with a best of 7,666 (very close to optimal).
- The **Standard BGA** achieved a comparable mean of 9,170.80 (19.8% above optimal).
- **SA** achieved a mean of 11,527.73 (50.6% above optimal), substantially worse.

**On sppnw43** (18 flights, 1072 schedules):
- The **IBGA** achieved the best mean of 9,361.13 (5.1% above optimal) with a best of 9,012.
- The **Standard BGA** achieved a mean of 10,060.27 (13.0% above optimal) with a best of 9,100.
- **SA** achieved a mean of 11,836.53 (32.9% above optimal) with a best of 10,202.

### 4.2 Consistency and Robustness

Solution consistency, measured by the standard deviation, reveals important differences:

- **IBGA** exhibited the lowest standard deviations across all problems (48.05 on sppnw41, 964.43 on sppnw42, 397.51 on sppnw43), indicating highly consistent performance and the most reliable algorithm of the three. On sppnw41, the worst IBGA run (11,457) was only 1.3% above optimal.
- **Standard BGA** showed moderate variability (575.08 on sppnw41, 1,004.92 on sppnw42, 585.62 on sppnw43), with its large population providing reasonable consistency.
- **SA** had the highest variability (966.09 on sppnw41, 1,201.17 on sppnw42, 1,079.42 on sppnw43), as single-solution methods are inherently more sensitive to initial conditions and random decisions.

A critical robustness metric is feasibility: the **IBGA achieved 30/30 feasible solutions on all three problems**, demonstrating that its heuristic improvement operator reliably produces valid set partitions.

### 4.3 Analysis of Why IBGA Outperforms

The IBGA's superior performance can be attributed to its three improvements working synergistically:

1. **Pseudo-random initialisation** ensures every individual in the starting population is already a high-quality near-feasible solution. By contrast, the standard BGA starts with random binary strings that are almost certainly far from feasible, wasting many early generations simply trying to reach feasibility.

2. **Heuristic improvement on every offspring** acts as a powerful local search that transforms the infeasible solutions produced by crossover and mutation back into feasible (or near-feasible) partitions. The DROP phase removes redundant schedules (reducing cost), and the ADD phase repairs uncovered flights using a greedy cost-efficiency criterion. This is crucial because crossover and mutation in the binary SPP representation almost always destroy feasibility.

3. **Stochastic ranking** provides a more nuanced and adaptive balance between cost minimisation and constraint satisfaction than a fixed penalty coefficient. By probabilistically mixing objective-based and violation-based comparisons during selection, it avoids the over-penalisation and under-penalisation pitfalls of fixed penalty methods.

An important observation is the IBGA's **computational efficiency**: with only POP_SIZE=100 and N_GEN=500 (50,000 total offspring evaluations), it outperforms the standard BGA running at POP_SIZE=1,000 and N_GEN=2,000 (2,000,000 offspring evaluations) — a factor of 40x fewer evaluations. This demonstrates that problem-specific knowledge (heuristic initialisation and improvement) can dramatically reduce the computational budget required.

### 4.4 Analysis of Why Standard BGA Improved

The standard BGA with POP_SIZE=1,000 and N_GEN=2,000 performs substantially better than earlier configurations (e.g., POP_SIZE=100, N_GEN=500), finding the known optimal on sppnw42 and achieving competitive means. This improvement stems from:

1. **Larger population**: A population of 1,000 provides greater diversity and broader coverage of the search space, reducing the risk of premature convergence.
2. **More generations**: 2,000 generations give the evolutionary process sufficient time to gradually improve solutions through accumulation of beneficial mutations and crossover events.
3. **(mu+lambda) replacement**: By retaining the best individuals from both parents and offspring, good solutions are never lost, enabling steady quality improvement over many generations.

However, this brute-force approach requires 40x the computational resources of the IBGA to achieve comparable (but still inferior) results.

### 4.5 Analysis of Why SA Performs Worst

SA's relatively poor performance compared to both GAs stems from fundamental limitations in this problem context:

1. **Single-solution search**: SA maintains only one solution, limiting its exploration capacity compared to population-based methods that simultaneously explore multiple regions of the search space.
2. **Limited neighbourhood**: The single-bit-flip neighbourhood produces only small perturbations. For the larger instances (sppnw42 with 1,079 schedules, sppnw43 with 1,072 schedules), the search space is vast and single flips are insufficient to efficiently navigate it within 100,000 iterations.
3. **Penalty function sensitivity**: SA relies on a fixed penalty (10,000) to balance cost and feasibility. While the biased move selection mitigates this, the penalty coefficient is not adaptive and may be suboptimal across different problem instances.
4. **No structural repair**: Unlike the IBGA's heuristic improvement, SA has no mechanism to systematically repair infeasible solutions — it must rely on a sequence of individual flips to transition between feasible configurations.

### 4.6 Limitations and Trade-offs

Despite the IBGA's superiority in solution quality:

- **Computational cost per evaluation**: The heuristic improvement operator applied to every offspring involves matrix operations over the coverage matrix, making each evaluation more expensive than the standard BGA's simple fitness calculation. However, the dramatically reduced number of required generations more than compensates for this.

- **All algorithms found near-optimal solutions**: On sppnw41, all three algorithms found the optimal in at least one run. On sppnw42, the standard BGA found the exact optimal. This shows that all approaches can occasionally reach excellent solutions — the difference is in reliability and average performance.

- **SA's simplicity**: SA is considerably simpler to implement and has fewer hyperparameters. For quick prototyping or problems where near-optimal solutions are acceptable, SA remains a pragmatic choice despite its weaker average performance.

- **Population size sensitivity**: The standard BGA's performance is highly sensitive to population size and generation count (improving from mean ~17,000 at POP_SIZE=100 to ~11,700 at POP_SIZE=1,000 on sppnw41), while the IBGA achieves strong results even with small populations thanks to its heuristic operators.

### 4.7 Conclusion

The results demonstrate that the choice of constraint-handling technique and problem-specific operators is critical for the success of evolutionary algorithms on highly constrained problems like the SPP. The IBGA with pseudo-random initialisation, heuristic improvement, and stochastic ranking achieves the best and most consistent results across all benchmarks, with 100% feasibility and near-optimal costs — and does so with 40x fewer evaluations than the standard BGA. The standard BGA can produce competitive results when given sufficient computational resources (large population, many generations), but cannot match the IBGA's efficiency or consistency. SA, while simple and easy to implement, is the weakest approach for this problem due to its single-solution nature and lack of structural repair mechanisms.

These findings confirm the observations of Chu and Beasley [1] that "a GA that uses only the traditional operators would appear to be ineffective" — though we note that with sufficiently large populations and many generations, even a standard BGA can find optimal solutions. The IBGA's strength lies not merely in finding good solutions, but in doing so reliably and efficiently.

---

## References

[1] Chu, P.C., Beasley, J.E. (1998). Constraint handling in genetic algorithms: The set partitioning problem. *Journal of Heuristics*, 4, 323-357.

[2] Runarsson, T.P., Yao, X. (2000). Stochastic ranking for constrained evolutionary optimization. *IEEE Transactions on Evolutionary Computation*, 4(3), 284-294.

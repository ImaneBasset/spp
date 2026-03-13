#!/usr/bin/env python3
"""
run_all.py  –  Run all three algorithms on all three SPP instances
==================================================================

Imports the three algorithm modules and runs a multi-problem,
multi-algorithm experiment, producing a combined results table
and saving to results_all.txt.

Usage
-----
  python run_all.py                  # all 3 algorithms × 3 problems, 30 runs
  python run_all.py --quick          # 5 runs (fast test)
  python run_all.py --problem 41     # only sppnw41
  python run_all.py --alg SA         # only Simulated Annealing
  python run_all.py --alg BGA        # only Standard BGA
  python run_all.py --alg IBGA       # only Improved BGA
  python run_all.py --runs 10        # 10 independent runs
"""

import argparse
import os
from typing import Dict, Any

import numpy as np

from spp_common import load_problem, run_experiment, default_data_dir
from sa_solver   import simulated_annealing
from bga_solver  import standard_bga
from ibga_solver import improved_bga


# ============================================================
# Default parameters  (same across all three problems)
# ============================================================

DEFAULT_PARAMS: Dict[str, Dict] = {
    'SA': dict(
        T0       = None,          # auto: 5 × mean column cost
        alpha    = None,          # auto: T0 → T0/1000 over max_iter steps
        max_iter = 2_000_000,
        penalty  = None,          # auto: max column cost
    ),
    'BGA': dict(
        pop_size = 100,
        n_gen    = 1000,
        pc       = 0.8,
        pm       = None,          # auto: 1/n
        penalty  = None,          # auto: max column cost
    ),
    'IBGA': dict(
        pop_size = 100,
        n_gen    = 500,
        pc       = 0.8,
        pm       = None,          # auto: 1/n
        Pf       = 0.45,
    ),
}

ALG_FN = {
    'SA':   simulated_annealing,
    'BGA':  standard_bga,
    'IBGA': improved_bga,
}


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='Run all SPP solvers (SA / BGA / IBGA)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--quick',   action='store_true',
                        help='5 runs instead of 30')
    parser.add_argument('--problem', type=str, default=None,
                        help='41, 42, or 43  (default: all three)')
    parser.add_argument('--alg',     type=str, default=None,
                        help='SA, BGA, or IBGA  (default: all three)')
    parser.add_argument('--runs',    type=int, default=30,
                        help='number of independent runs per algorithm/problem')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='directory containing sppnw4*.txt files')
    args = parser.parse_args()

    n_runs   = 5 if args.quick else args.runs
    problems = ['41', '42', '43'] if args.problem is None else [args.problem]
    alg_names = list(ALG_FN.keys()) if args.alg is None else [args.alg.upper()]
    data_dir  = args.data_dir or default_data_dir()

    sep = '=' * 65
    all_results: Dict[str, Dict[str, Any]] = {}

    for pid in problems:
        pname = f'sppnw{pid}'
        prob  = load_problem(pid, data_dir)
        print(f"\n{sep}")
        print(f"  Problem : {pname}   "
              f"(rows={prob.m}, cols={prob.n}, max_cost={int(np.max(prob.costs))})")
        print(sep)
        all_results[pname] = {}

        for aname in alg_names:
            print(f"\n  -- {aname} ({n_runs} runs) --")
            res = run_experiment(prob, ALG_FN[aname],
                                 n_runs=n_runs, verbose=True,
                                 **DEFAULT_PARAMS[aname])
            all_results[pname][aname] = res
            print(f"\n  Summary: mean={res['mean']:.2f}  "
                  f"std={res['std']:.2f}  "
                  f"best={res['best']}  worst={res['worst']}")

    # ---- Combined summary table ----
    print(f"\n\n{sep}")
    print(f"  RESULTS TABLE  –  {n_runs} Independent Runs")
    print(sep)
    print(f"  {'Problem':<12} {'Alg':<6} {'Mean':>10} {'Std':>10} "
          f"{'Best':>8} {'Worst':>8}")
    print("  " + "-" * 58)
    for pname in [f'sppnw{p}' for p in problems]:
        for aname in alg_names:
            if pname in all_results and aname in all_results[pname]:
                r = all_results[pname][aname]
                print(f"  {pname:<12} {aname:<6} "
                      f"{r['mean']:>10.2f} {r['std']:>10.2f} "
                      f"{r['best']:>8d} {r['worst']:>8d}")
        print()

    # ---- Save combined results ----
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'results_all.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(f"SPP Results – {n_runs} Independent Runs\n")
        f.write("=" * 65 + "\n\n")
        for pname in [f'sppnw{p}' for p in problems]:
            f.write(f"Problem: {pname}\n")
            f.write("-" * 45 + "\n")
            for aname in alg_names:
                if pname in all_results and aname in all_results[pname]:
                    r = all_results[pname][aname]
                    f.write(f"  {aname}: mean={r['mean']:.2f}  "
                            f"std={r['std']:.2f}  "
                            f"best={r['best']}  worst={r['worst']}\n")
                    f.write(f"       all runs: {r['results']}\n")
            f.write("\n")
    print(f"\nResults saved to: {out_path}")


if __name__ == '__main__':
    main()

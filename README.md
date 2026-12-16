# Generalized Assignment Problem (GAP) Project

This project develops and documents a solution approach for a Generalized Assignment Problem (GAP). The implementation uses a genetic algorithm for heuristic optimization, SciPy/HiGHS mixed-integer programming for exact verification of selected instances, and the OR-Library GAP benchmark files for testing.

The project also includes an interim PowerPoint presentation that frames the problem as order-picking in a warehouse.

## Table of Contents

- [Project Goal](#project-goal)
- [Business Problem](#business-problem)
- [Mathematical Model](#mathematical-model)
- [Project Structure](#project-structure)
- [Data Format](#data-format)
- [Implementation](#implementation)
- [Installation](#installation)
- [Running the Genetic Algorithm](#running-the-genetic-algorithm)
- [Running Exact Verification](#running-exact-verification)
- [Running Tests](#running-tests)
- [Benchmark Instances](#benchmark-instances)
- [Interpreting Results](#interpreting-results)
- [Interim Presentation](#interim-presentation)
- [Limitations and Future Work](#limitations-and-future-work)
- [References](#references)

## Project Goal

The goal is to assign every job to exactly one agent while ensuring that the resource consumption of the assigned jobs does not exceed each agent's capacity.

The project supports two objective interpretations:

- **Profit maximization:** maximize the sum of the profit matrix values.
- **Cost minimization:** minimize the sum of the objective/cost matrix values.

The default genetic algorithm mode is profit maximization. Exact verification is configured to minimize the matrix values, making it suitable for cost-oriented benchmark instances.

## Business Problem

In the warehouse example, the agents represent warehouse workers and the jobs represent customer orders.

- A worker has a limited shift capacity.
- The time required to pick an order can differ between workers.
- The cost of assigning an order to a worker can differ by worker and order.
- An order must be assigned to one worker and must not be split.
- The objective is to minimize total picking cost.

The preliminary report asks:

> How should the daily orders be assigned to the workers so that the total picking cost is minimal without any worker exceeding the available shift capacity?

## Mathematical Model

### Sets

- `I = {1, ..., m}`: set of agents/workers.
- `J = {1, ..., n}`: set of jobs/orders.

### Parameters

- `c[i][j]`: profit or cost of assigning job `j` to agent `i`.
- `a[i][j]`: resource consumed by job `j` on agent `i`.
- `b[i]`: capacity of agent `i`.

### Decision Variable

```text
x[i][j] = 1  if agent i is assigned job j
x[i][j] = 0  otherwise
```

### Objective

Profit maximization:

```text
maximize Z = sum(i in I) sum(j in J) c[i][j] * x[i][j]
```

Cost minimization:

```text
minimize Z = sum(i in I) sum(j in J) c[i][j] * x[i][j]
```

### Constraints

Every job is assigned exactly once:

```text
sum(i in I) x[i][j] = 1, for every job j
```

Every agent stays within capacity:

```text
sum(j in J) a[i][j] * x[i][j] <= b[i], for every agent i
```

Every decision variable is binary:

```text
x[i][j] is in {0, 1}
```

The GAP is NP-hard. Heuristic methods can produce good solutions quickly, but exact optimization is needed to prove optimality.

## Project Structure

```text
GAP Project/
|-- gap_ga.py
|-- exact_check.py
|-- test_gap_ga.py
|-- gap1.txt through gap12.txt
|-- GAP Project – Interim Results.pptx
|-- .venv/
`-- README.md
```

| File | Purpose |
|---|---|
| `gap_ga.py` | Reads benchmark data, implements feasibility repair, local search, and the genetic algorithm, and provides the command-line interface. |
| `exact_check.py` | Formulates one selected benchmark instance as a SciPy/HiGHS binary MILP and reports a proven optimum. |
| `test_gap_ga.py` | Tests parsing, reference values, feasible construction, minimization, output formatting, and the largest test instance. |
| `gap1.txt`–`gap12.txt` | OR-Library-style generalized assignment benchmark input files. |
| `GAP Project – Interim Results.pptx` | Interim presentation covering the business context, GAP transformation, mathematical model, and small example. |
| `.venv/` | Local Python virtual environment for this project. It should not normally be committed or redistributed. |

## Data Format

Each `gap*.txt` file uses the whitespace-delimited OR-Library GAP format:

```text
number_of_instances
agent_count job_count
profit/cost matrix, ordered by agent
resource matrix, ordered by agent
agent capacities
```

The pattern repeats for each instance in the file.

`read_instances()` parses the entire file and validates:

- That data is present.
- That dimensions are positive.
- That the file is not truncated.
- That no unexpected values remain after the declared instances.

Each parsed `Instance` contains:

- Instance name
- Profit/cost matrix
- Resource matrix
- Agent capacities
- Maximization reference value, if available
- Minimization reference value, if available

## Implementation

### Feasibility Repair

`construct_feasible()` starts with a list of preferred agents, then repairs capacity violations.

It first attempts greedy repair:

1. Find overloaded agents.
2. Identify jobs assigned to overloaded agents.
3. Move eligible jobs to agents with remaining capacity.
4. Prefer moves with low cost or high profit, depending on the objective.

If greedy repair fails, the function uses multiple restarts and a small simulated-annealing-style overload minimization procedure.

### Feasible Crossover

`_feasible_crossover()` combines two parent assignments:

- Jobs are processed in random order.
- A parent's assignment is accepted only if the target agent has enough capacity.
- Random feasible mutations are applied.

This crossover does not require rebuilding capacity state for the whole population at every step.

### Local Search

`_improve_assignment()` applies deterministic neighborhood improvements:

- **One-job moves:** move a job to another feasible agent.
- **Two-job swaps:** exchange agents for a pair of jobs while preserving both capacities.

The search continues until no objective-improving feasible move or swap remains.

In minimization mode, moves and swaps that reduce cost are accepted. In maximization mode, moves and swaps that increase profit are accepted.

### Genetic Algorithm

`solve_instance()` runs multiple GA restarts:

1. Create a feasible population.
2. Improve every candidate with local search.
3. Sort candidates by objective value.
4. Preserve elite candidates.
5. Select parents using tournament selection.
6. Build a child from parent preferences.
7. Apply random mutations.
8. Repair and improve the child.
9. Increase the mutation rate after 40 generations of no improvement.
10. Return the best assignment found across all runs.

The output is deterministic for a fixed seed because it creates controlled `random.Random` instances.

## Installation

### Windows

Open PowerShell in the project directory.

Create a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy scipy
```

The exact checker and GA use:

- **Python**
- **NumPy**
- **SciPy**
- **SciPy HiGHS MILP solver**

The tests use only the Python standard library and the project modules.

If package installation is blocked by a PowerShell execution policy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Running the Genetic Algorithm

Solve all 12 benchmark files with the default settings:

```powershell
.\.venv\Scripts\python.exe gap_ga.py
```

Solve one file:

```powershell
.\.venv\Scripts\python.exe gap_ga.py --data gap12.txt
```

Configure the population, generations, runs, and seed:

```powershell
.\.venv\Scripts\python.exe gap_ga.py --data gap12.txt --population 60 --generations 150 --runs 5 --seed 2026
```

Run cost minimization:

```powershell
.\.venv\Scripts\python.exe gap_ga.py --data gap1.txt --objective minimize
```

Available CLI arguments:

| Argument | Default | Meaning |
|---|---:|---|
| `--data` | All `gap1.txt`–`gap12.txt` | Solve one benchmark file. |
| `--population` | `40` | Number of candidates in each population. |
| `--generations` | `100` | Number of evolutionary generations per run. |
| `--runs` | `2` | Number of independent GA runs. |
| `--seed` | `2026` | Seed for deterministic master random-number generation. |
| `--objective` | `maximize` | Use `maximize` for profit or `minimize` for cost. |

Example GA output:

```text
c515-1: cost=261, gap to reference: 0.00%, runtime=0.125 seconds
  Agent 1: jobs 3, 8; resource 29/36
```

## Running Exact Verification

The exact checker accepts a file name and a one-based instance number:

```powershell
.\.venv\Scripts\python.exe exact_check.py gap1.txt 1
```

Example:

```text
c515-1 lowest cost: 261 | proven optimal: True
```

It:

1. Loads the selected benchmark instance.
2. Builds one binary variable for every `(agent, job)` pair.
3. Minimizes the objective matrix.
4. Requires every job to have exactly one assigned agent.
5. Requires each agent's resource sum to stay within capacity.
6. Uses SciPy `milp()` with integrality and binary bounds.
7. Reports the HiGHS result status.

`proved optimal` is `True` when the solver status equals zero.

## Running Tests

Run the project test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

The suite verifies:

- All 12 data files can be parsed.
- All five instances in each file are discovered.
- Maximization and minimization reference values are attached.
- A repaired assignment is feasible and correctly scored.
- The first instance of `gap12.txt` can be repaired feasibly.
- Cost minimization returns the known small-instance optimum.
- Printed output includes cost, reference gap, runtime, and feasibility context.

## Benchmark Instances

There are 12 benchmark files, each containing five instances. The tests confirm the following dimensions:

| File | Agents | Jobs | Instances |
|---|---:|---:|---:|
| `gap1.txt` | 5 | 15 | 5 |
| `gap2.txt` | 5 | 20 | 5 |
| `gap3.txt` | 5 | 25 | 5 |
| `gap4.txt` | 5 | 30 | 5 |
| `gap5.txt` | 8 | 24 | 5 |
| `gap6.txt` | 8 | 32 | 5 |
| `gap7.txt` | 8 | 40 | 5 |
| `gap8.txt` | 8 | 48 | 5 |
| `gap9.txt` | 10 | 30 | 5 |
| `gap10.txt` | 10 | 40 | 5 |
| `gap11.txt` | 10 | 50 | 5 |
| `gap12.txt` | 10 | 60 | 5 |

The largest instance is `gap12.txt`, with 10 agents and 60 jobs. This represents 10 binary decisions per job and 60 assignment constraints plus 10 capacity constraints in the exact MILP.

The file parser also includes established OR-Library reference values for both profit maximization and cost minimization.

The GAP values should be interpreted according to the active objective:

```text
Maximization gap = (reference - result) / reference * 100
Minimization gap = (result - reference) / reference * 100
```

Thus, a gap of `0.00%` means that the GA result matches the available reference value.

## Interpreting Results

The solver prints a separate line for every agent:

```text
Agent 1: jobs 2, 5, 9; resource 31/36
```

This shows:

- Which jobs are assigned to the agent.
- Total resource used.
- Agent capacity.

Before reporting success, `print_solution()` verifies that:

- One agent is assigned to every job.
- Agent indices are valid.
- Every capacity constraint is satisfied.

Runtime is measured per instance using `time.perf_counter()`.

## Interim Presentation

`GAP Project – Interim Results.pptx` contains the interim business and mathematical analysis:

1. Warehouse order-picking context.
2. Why worker assignment affects cost.
3. The business goal and research question.
4. The mapping from agents and jobs to workers and orders.
5. Decision variables and constraints.
6. A small four-order/two-worker example.
7. A comparison of an infeasible cheapest plan with a feasible cost-minimal plan.

The presentation also cites CRISP-DM, Martello and Toth, Ross and Soland, and Wikipedia's GAP overview.

## Limitations and Future Work

- The GA is heuristic and does not prove global optimality.
- Exact verification currently requires a SciPy/HiGHS installation.
- The exact script accepts one file and one instance number; it does not batch every instance automatically.
- Reference values are embedded in the source and should be updated or replaced if project data changes.
- The implementation has no CSV/JSON export for repeated experiment results.
- Runtime and solution quality should be recorded across many seeds for a scientific final report.
- Future work could add benchmark tables, statistical comparison across seeds, convergence plots, and a comparison with exact optimum results.
- The current repair and local-search logic should be stress-tested on additional GAP datasets and infeasible instances.

For the final report, recommended experiments include:

1. Run every instance with at least 10 independent seeds.
2. Record best, mean, median, standard deviation, runtime, and reference gap.
3. Vary population size and generation count.
4. Compare `--objective maximize` and `--objective minimize`.
5. Compare GA results with exact SciPy/HiGHS values.
6. Include representative assignment tables and capacity utilization.
7. Identify which instances are solved exactly and where gaps remain.

## References

- Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., and Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide.*
- Martello, S. and Toth, P. (1990). *Knapsack Problems: Algorithms and Computer Implementations.* Chapter 7, Generalized Assignment Problem. Wiley.
- Ross, G. T. and Soland, R. M. (1975). A branch and bound algorithm for the generalized assignment problem. *Mathematical Programming*, 8, 91–103.
- OR-Library GAP benchmark data: `https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files`
- Wikipedia: Generalized assignment problem.

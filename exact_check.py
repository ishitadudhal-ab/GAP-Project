"""Exact check: solve one GAP problem to proven optimality with HiGHS (via SciPy)."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from gap_ga import read_instances

file_name = sys.argv[1]            # e.g. gap1.txt
number = int(sys.argv[2])          # problem 1 to 5

inst = read_instances(Path(file_name))[number - 1]
m, n = inst.agent_count, inst.job_count
cost = np.array(inst.profits).ravel()        # x[i, j] is at position i*n + j

one_worker = np.zeros((n, m * n))            # constraint (1): each job once
capacity = np.zeros((m, m * n))              # constraint (2): capacity
for i in range(m):
    for j in range(n):
        one_worker[j, i * n + j] = 1
        capacity[i, i * n + j] = inst.resources[i][j]

result = milp(
    cost,                                    # objective: minimize total cost
    integrality=np.ones(m * n),              # constraint (3): x is 0 or 1
    bounds=Bounds(0, 1),
    constraints=[
        LinearConstraint(one_worker, 1, 1),
        LinearConstraint(capacity, -np.inf, inst.capacities),
    ],
)
print(inst.name, "lowest cost:", round(result.fun), "| proven optimal:", result.status == 0)
"""Genetic algorithm for the OR-Library generalized assignment benchmark."""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path


DATA_SOURCE = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files"
REFERENCE_VALUES = {
    "gap1": (336, 327, 339, 341, 326),
    "gap2": (434, 436, 420, 419, 428),
    "gap3": (580, 564, 573, 570, 564),
    "gap4": (656, 644, 673, 647, 664),
    "gap5": (563, 558, 564, 568, 559),
    "gap6": (761, 759, 758, 752, 747),
    "gap7": (942, 949, 968, 945, 951),
    "gap8": (1133, 1134, 1141, 1117, 1127),
    "gap9": (709, 717, 712, 723, 706),
    "gap10": (958, 963, 960, 947, 947),
    "gap11": (1139, 1178, 1195, 1171, 1171),
    "gap12": (1451, 1449, 1433, 1447, 1446),
}
MINIMIZE_REFERENCE_VALUES = {
    "gap1": (261, 269, 256, 274, 251),
    "gap2": (277, 269, 260, 269, 267),
    "gap3": (438, 415, 446, 430, 411),
    "gap4": (423, 424, 426, 395, 406),
    "gap5": (403, 389, 383, 384, 396),
    "gap6": (525, 527, 519, 516, 521),
    "gap7": (646, 662, 662, 645, 649),
    "gap8": (797, 783, 800, 789, 792),
    "gap9": (482, 476, 496, 497, 488),
    "gap10": (638, 638, 654, 635, 639),
    "gap11": (573, 583, 589, 578, 581),
    "gap12": (974, 956, 941, 954, 945),
}


@dataclass(frozen=True)
class Instance:
    name: str
    profits: tuple[tuple[int, ...], ...]
    resources: tuple[tuple[int, ...], ...]
    capacities: tuple[int, ...]
    reference_value: int | None = None
    minimize_reference_value: int | None = None

    @property
    def agent_count(self) -> int:
        return len(self.profits)

    @property
    def job_count(self) -> int:
        return len(self.profits[0])


@dataclass(frozen=True)
class _Candidate:
    assignment: list[int]
    value: int


def read_instances(path: Path) -> list[Instance]:
    """Read the whitespace-delimited format used by OR-Library."""
    values = [int(value) for value in path.read_text(encoding="utf-8").split()]
    if not values:
        raise ValueError(f"No data found in {path}")

    cursor = 0

    def take(count: int) -> list[int]:
        nonlocal cursor
        end = cursor + count
        if end > len(values):
            raise ValueError(f"Unexpected end of data in {path}")
        result = values[cursor:end]
        cursor = end
        return result

    instance_count = take(1)[0]
    instances: list[Instance] = []
    for index in range(instance_count):
        agent_count, job_count = take(2)
        if agent_count < 1 or job_count < 1:
            raise ValueError(f"Invalid dimensions in instance {index + 1}")

        profits = tuple(
            tuple(take(job_count)) for _ in range(agent_count)
        )
        resources = tuple(
            tuple(take(job_count)) for _ in range(agent_count)
        )
        capacities = tuple(take(agent_count))
        name = f"c{agent_count}{job_count}-{index + 1}"
        data_name = Path(path).stem.lower()
        reference_values = REFERENCE_VALUES.get(data_name, ())
        reference = reference_values[index] if index < len(reference_values) else None
        minimize_reference_values = MINIMIZE_REFERENCE_VALUES.get(data_name, ())
        minimize_reference = (
            minimize_reference_values[index]
            if index < len(minimize_reference_values)
            else None
        )
        instances.append(
            Instance(
                name,
                profits,
                resources,
                capacities,
                reference,
                minimize_reference,
            )
        )

    if cursor != len(values):
        raise ValueError(f"Unexpected extra values in {path}")
    return instances


def score(instance: Instance, assignment: list[int]) -> tuple[int, list[int], bool]:
    if len(assignment) != instance.job_count:
        raise ValueError("Assignment must specify one agent for every job")

    loads = [0] * instance.agent_count
    total_profit = 0
    for job, agent in enumerate(assignment):
        if not 0 <= agent < instance.agent_count:
            raise ValueError(f"Invalid agent index {agent} for job {job + 1}")
        loads[agent] += instance.resources[agent][job]
        total_profit += instance.profits[agent][job]
    feasible = all(load <= capacity for load, capacity in zip(loads, instance.capacities))
    return total_profit, loads, feasible


def construct_feasible(
    instance: Instance,
    preferences: list[int],
    rng: random.Random,
    minimize: bool = False,
    annealing_steps: int | None = None,
    annealing_restarts: int = 3,
) -> list[int]:
    """Repair preferred agents into a capacity-feasible assignment."""
    if len(preferences) != instance.job_count:
        raise ValueError("Preferences must specify one agent for every job")
    if any(not 0 <= agent < instance.agent_count for agent in preferences):
        raise ValueError("Preferences contain an invalid agent index")
    if annealing_restarts < 1:
        raise ValueError("annealing_restarts must be at least 1")
    if annealing_steps is not None and annealing_steps < 1:
        raise ValueError("annealing_steps must be at least 1")

    def greedy_repair(starting_assignment: list[int]) -> list[int] | None:
        assignment = starting_assignment.copy()
        loads = [0] * instance.agent_count
        for job, agent in enumerate(assignment):
            loads[agent] += instance.resources[agent][job]

        while True:
            overloaded_agents = {
                agent
                for agent, (load, capacity) in enumerate(
                    zip(loads, instance.capacities)
                )
                if load > capacity
            }
            if not overloaded_agents:
                return assignment

            best_move: tuple[int, int] | None = None
            best_key: tuple[int, int, int, float] | None = None
            for job, source in enumerate(assignment):
                if source not in overloaded_agents:
                    continue
                targets = [
                    agent
                    for agent in range(instance.agent_count)
                    if agent != source
                    and loads[agent] + instance.resources[agent][job]
                    <= instance.capacities[agent]
                ]
                if not targets:
                    continue
                target = min(
                    targets,
                    key=lambda agent: (
                        instance.profits[agent][job]
                        if minimize
                        else -instance.profits[agent][job]
                    ),
                )
                key = (
                    len(targets),
                    instance.profits[target][job]
                    if minimize
                    else -instance.profits[target][job],
                    -instance.resources[source][job],
                    rng.random(),
                )
                if best_key is None or key < best_key:
                    best_move, best_key = (job, target), key

            if best_move is None:
                return None

            job, target = best_move
            source = assignment[job]
            loads[source] -= instance.resources[source][job]
            loads[target] += instance.resources[target][job]
            assignment[job] = target

    repaired = greedy_repair(preferences)
    if repaired is not None:
        return repaired

    if instance.agent_count < 2:
        raise ValueError(
            f"Could not repair a feasible assignment for {instance.name}"
        )

    max_steps = (
        annealing_steps
        if annealing_steps is not None
        else max(750, instance.job_count * instance.agent_count * 10)
    )
    restart_count = annealing_restarts
    for restart in range(restart_count):
        assignment = (
            preferences.copy()
            if restart == 0
            else [rng.randrange(instance.agent_count) for _ in range(instance.job_count)]
        )
        if restart > 0:
            repaired = greedy_repair(assignment)
            if repaired is not None:
                return repaired

        loads = [0] * instance.agent_count
        for job, agent in enumerate(assignment):
            loads[agent] += instance.resources[agent][job]
        overload = sum(
            max(0, load - capacity) ** 2
            for load, capacity in zip(loads, instance.capacities)
        )

        for step in range(max_steps):
            if overload == 0:
                return assignment

            overloaded_jobs = [
                job
                for job, agent in enumerate(assignment)
                if loads[agent] > instance.capacities[agent]
            ]
            job = rng.choice(overloaded_jobs)
            source = assignment[job]
            target = rng.randrange(instance.agent_count - 1)
            if target >= source:
                target += 1

            source_load = loads[source]
            target_load = loads[target]
            source_resource = instance.resources[source][job]
            target_resource = instance.resources[target][job]
            new_overload = (
                overload
                - max(0, source_load - instance.capacities[source]) ** 2
                - max(0, target_load - instance.capacities[target]) ** 2
                + max(
                    0,
                    source_load - source_resource - instance.capacities[source],
                )
                ** 2
                + max(
                    0,
                    target_load + target_resource - instance.capacities[target],
                )
                ** 2
            )
            temperature = 8 * (1 - step / max_steps) + 0.05
            if new_overload <= overload or rng.random() < math.exp(
                (overload - new_overload) / temperature
            ):
                loads[source] -= source_resource
                loads[target] += target_resource
                assignment[job] = target
                overload = new_overload

    raise ValueError(
        f"Could not repair a feasible assignment for {instance.name} "
        f"after {restart_count} annealing attempts of {max_steps:,} steps"
    )


def _feasible_crossover(
    instance: Instance,
    parent_a: list[int],
    parent_b: list[int],
    rng: random.Random,
    mutation_rate: float,
) -> list[int]:
    assignment = parent_a.copy()
    loads = [0] * instance.agent_count
    for job, agent in enumerate(assignment):
        loads[agent] += instance.resources[agent][job]

    job_order = list(range(instance.job_count))
    rng.shuffle(job_order)
    for job in job_order:
        if rng.random() < 0.5:
            source = assignment[job]
            target = parent_b[job]
            if (
                target != source
                and loads[target] + instance.resources[target][job]
                <= instance.capacities[target]
            ):
                loads[source] -= instance.resources[source][job]
                loads[target] += instance.resources[target][job]
                assignment[job] = target

    for job in job_order:
        if rng.random() < mutation_rate:
            source = assignment[job]
            target = rng.randrange(instance.agent_count)
            if (
                target != source
                and loads[target] + instance.resources[target][job]
                <= instance.capacities[target]
            ):
                loads[source] -= instance.resources[source][job]
                loads[target] += instance.resources[target][job]
                assignment[job] = target

    return assignment


def _improve_assignment(
    instance: Instance, assignment: list[int], minimize: bool = False
) -> tuple[list[int], int]:
    """Apply objective-improving feasible single-job moves and two-job swaps."""
    result = assignment.copy()
    value, loads, feasible = score(instance, result)
    if not feasible:
        raise ValueError("Local search requires a feasible assignment")

    while True:
        best_delta = 0
        best_action: tuple[str, int, int, int] | None = None
        for job, source in enumerate(result):
            for target in range(instance.agent_count):
                if target == source:
                    continue
                if (
                    loads[target] + instance.resources[target][job]
                    > instance.capacities[target]
                ):
                    continue
                delta = instance.profits[target][job] - instance.profits[source][job]
                if (delta < best_delta) if minimize else (delta > best_delta):
                    best_delta = delta
                    best_action = ("move", job, target, -1)

        for first in range(instance.job_count):
            first_agent = result[first]
            for second in range(first + 1, instance.job_count):
                second_agent = result[second]
                if first_agent == second_agent:
                    continue
                first_load = (
                    loads[first_agent]
                    - instance.resources[first_agent][first]
                    + instance.resources[first_agent][second]
                )
                second_load = (
                    loads[second_agent]
                    - instance.resources[second_agent][second]
                    + instance.resources[second_agent][first]
                )
                if (
                    first_load > instance.capacities[first_agent]
                    or second_load > instance.capacities[second_agent]
                ):
                    continue
                delta = (
                    instance.profits[second_agent][first]
                    + instance.profits[first_agent][second]
                    - instance.profits[first_agent][first]
                    - instance.profits[second_agent][second]
                )
                if (delta < best_delta) if minimize else (delta > best_delta):
                    best_delta = delta
                    best_action = ("swap", first, second, -1)

        if best_action is None:
            return result, value
        action, first, second, _ = best_action
        if action == "move":
            source = result[first]
            loads[source] -= instance.resources[source][first]
            loads[second] += instance.resources[second][first]
            result[first] = second
        else:
            first_agent = result[first]
            second_agent = result[second]
            loads[first_agent] += (
                instance.resources[first_agent][second]
                - instance.resources[first_agent][first]
            )
            loads[second_agent] += (
                instance.resources[second_agent][first]
                - instance.resources[second_agent][second]
            )
            result[first], result[second] = second_agent, first_agent
        value += best_delta


def improve_assignment(
    instance: Instance, assignment: list[int], minimize: bool = False
) -> list[int]:
    result, _ = _improve_assignment(instance, assignment, minimize=minimize)
    return result


def solve_instance(
    instance: Instance,
    population_size: int = 40,
    generations: int = 100,
    runs: int = 2,
    seed: int = 2026,
    minimize: bool = False,
) -> tuple[list[int], int]:
    if population_size < 2 or generations < 0 or runs < 1:
        raise ValueError("Use population_size >= 2, generations >= 0, and runs >= 1")

    master_rng = random.Random(seed)
    best_assignment: list[int] | None = None
    best_value: int | None = None
    elite_count = max(1, population_size // 20)
    tournament_size = min(3, population_size)
    max_candidate_attempts = max(10, population_size)

    def candidate_from_assignment(assignment: list[int]) -> _Candidate:
        improved, value = _improve_assignment(
            instance, assignment, minimize=minimize
        )
        return _Candidate(improved, value)

    def create_candidate(
        preferences: list[int],
        rng: random.Random,
        annealing_steps: int | None = None,
        annealing_restarts: int = 3,
    ) -> _Candidate:
        assignment = construct_feasible(
            instance,
            preferences,
            rng,
            minimize=minimize,
            annealing_steps=annealing_steps,
            annealing_restarts=annealing_restarts,
        )
        return candidate_from_assignment(assignment)

    for _ in range(runs):
        rng = random.Random(master_rng.randrange(2**63))
        population: list[_Candidate] = []
        for _ in range(population_size):
            last_error: ValueError | None = None
            for _ in range(max_candidate_attempts):
                preferences = [
                    rng.randrange(instance.agent_count)
                    for _ in range(instance.job_count)
                ]
                try:
                    population.append(create_candidate(preferences, rng))
                    break
                except ValueError as error:
                    last_error = error
            else:
                raise RuntimeError(
                    f"Could not create a feasible initial population for "
                    f"{instance.name} after {max_candidate_attempts} attempts"
                ) from last_error

        run_best = (min if minimize else max)(
            candidate.value for candidate in population
        )
        stale_generations = 0
        for _ in range(generations):
            population.sort(
                key=lambda candidate: candidate.value,
                reverse=not minimize,
            )
            generation_best = population[0].value
            if (generation_best < run_best) if minimize else (generation_best > run_best):
                run_best = generation_best
                stale_generations = 0
            else:
                stale_generations += 1

            next_population = [
                _Candidate(candidate.assignment.copy(), candidate.value)
                for candidate in population[:elite_count]
            ]
            while len(next_population) < population_size:
                select_best = min if minimize else max
                parent_a = select_best(
                    (rng.choice(population) for _ in range(tournament_size)),
                    key=lambda candidate: candidate.value,
                )
                parent_b = select_best(
                    (rng.choice(population) for _ in range(tournament_size)),
                    key=lambda candidate: candidate.value,
                )
                preferences = [
                    parent_a.assignment[job]
                    if rng.random() < 0.5
                    else parent_b.assignment[job]
                    for job in range(instance.job_count)
                ]
                mutation_rate = 0.12 if stale_generations < 40 else 0.25
                for job in range(instance.job_count):
                    if rng.random() < mutation_rate:
                        preferences[job] = rng.randrange(instance.agent_count)
                try:
                    child = create_candidate(
                        preferences,
                        rng,
                        annealing_steps=max(
                            100,
                            instance.job_count * instance.agent_count * 2,
                        ),
                        annealing_restarts=1,
                    )
                except ValueError:
                    child_assignment = _feasible_crossover(
                        instance,
                        parent_a.assignment,
                        parent_b.assignment,
                        rng,
                        mutation_rate,
                    )
                    child = candidate_from_assignment(child_assignment)
                next_population.append(child)
            population = next_population

        run_candidate = (min if minimize else max)(
            population, key=lambda candidate: candidate.value
        )
        run_value = run_candidate.value
        if best_value is None or (
            (run_value < best_value) if minimize else (run_value > best_value)
        ):
            best_assignment = run_candidate.assignment.copy()
            best_value = run_value

    if best_assignment is None or best_value is None:
        raise RuntimeError(f"No solution produced for {instance.name}")
    return best_assignment, best_value


def print_solution(
    instance: Instance,
    assignment: list[int],
    value: int,
    minimize: bool = False,
    runtime_seconds: float | None = None,
) -> None:
    _, loads, feasible = score(instance, assignment)
    if not feasible:
        raise RuntimeError(f"Solver returned an infeasible assignment for {instance.name}")

    reference = (
        instance.minimize_reference_value if minimize else instance.reference_value
    )
    gap = (
        100
        * (value - reference if minimize else reference - value)
        / reference
        if reference is not None
        else None
    )
    gap_text = f", gap to reference: {gap:.2f}%" if gap is not None else ""
    objective_name = "cost" if minimize else "profit"
    runtime_text = (
        f", runtime={runtime_seconds:.3f} seconds"
        if runtime_seconds is not None
        else ""
    )
    print(f"{instance.name}: {objective_name}={value}{gap_text}{runtime_text}")
    for agent, (load, capacity) in enumerate(zip(loads, instance.capacities), start=1):
        jobs = [str(job + 1) for job, assigned_agent in enumerate(assignment) if assigned_agent == agent - 1]
        print(
            f"  Agent {agent}: jobs {', '.join(jobs)}; "
            f"resource {load}/{capacity}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Solve only this OR-Library data file; by default solve gap1.txt through gap12.txt",
    )
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--objective",
        choices=("maximize", "minimize"),
        default="maximize",
        help="Maximize the objective matrix as profit (default) or minimize it as cost",
    )
    args = parser.parse_args()

    if args.data is None:
        data_files = [
            Path(__file__).with_name(f"gap{number}.txt")
            for number in range(1, 13)
        ]
        missing_files = [path for path in data_files if not path.is_file()]
        if missing_files:
            missing = ", ".join(path.name for path in missing_files)
            raise FileNotFoundError(
                f"Missing OR-Library data file(s): {missing}. "
                f"Download them from {DATA_SOURCE}/."
            )
    else:
        data_files = [args.data]

    minimize = args.objective == "minimize"
    for data_file in data_files:
        print(f"\nData file: {data_file.name}")
        instances = read_instances(data_file)
        for instance in instances:
            start_time = time.perf_counter()
            assignment, value = solve_instance(
                instance,
                population_size=args.population,
                generations=args.generations,
                runs=args.runs,
                seed=args.seed,
                minimize=minimize,
            )
            runtime_seconds = time.perf_counter() - start_time
            print_solution(
                instance,
                assignment,
                value,
                minimize=minimize,
                runtime_seconds=runtime_seconds,
            )


if __name__ == "__main__":
    main()

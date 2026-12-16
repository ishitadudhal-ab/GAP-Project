import unittest
from pathlib import Path
import random
import re
from contextlib import redirect_stdout
from io import StringIO

from gap_ga import (
    Instance,
    MINIMIZE_REFERENCE_VALUES,
    REFERENCE_VALUES,
    construct_feasible,
    print_solution,
    read_instances,
    score,
    solve_instance,
)


class GapGaTests(unittest.TestCase):
    def test_reads_all_gap_files_and_reference_values(self) -> None:
        for number in range(1, 13):
            with self.subTest(data_file=f"gap{number}.txt"):
                path = Path(__file__).with_name(f"gap{number}.txt")
                instances = read_instances(path)

                self.assertEqual(len(instances), 5)
                self.assertEqual(
                    [instance.reference_value for instance in instances],
                    list(REFERENCE_VALUES[f"gap{number}"]),
                )
                self.assertEqual(
                    [instance.minimize_reference_value for instance in instances],
                    list(MINIMIZE_REFERENCE_VALUES[f"gap{number}"]),
                )
                self.assertTrue(
                    all(instance.agent_count >= 1 for instance in instances)
                )
                self.assertTrue(
                    all(instance.job_count >= 1 for instance in instances)
                )
                self.assertTrue(
                    all(
                        re.fullmatch(r"c\d+-\d+", instance.name)
                        for instance in instances
                    )
                )

    def test_constructed_assignment_is_feasible_and_scored(self) -> None:
        instance = read_instances(Path(__file__).with_name("gap1.txt"))[0]
        assignment = construct_feasible(
            instance, [0] * instance.job_count, random.Random(7)
        )

        value, loads, feasible = score(instance, assignment)

        self.assertEqual(len(assignment), instance.job_count)
        self.assertTrue(feasible)
        self.assertEqual(value, sum(
            instance.profits[agent][job]
            for job, agent in enumerate(assignment)
        ))
        self.assertTrue(all(
            load <= capacity
            for load, capacity in zip(loads, instance.capacities)
        ))

    def test_constructs_feasible_assignment_for_largest_instance(self) -> None:
        instance = read_instances(Path(__file__).with_name("gap12.txt"))[0]
        preference_rng = random.Random(12)
        preferences = [
            preference_rng.randrange(instance.agent_count)
            for _ in range(instance.job_count)
        ]

        assignment = construct_feasible(
            instance, preferences, random.Random(2026)
        )

        self.assertTrue(score(instance, assignment)[2])

    def test_solve_instance_can_minimize_costs(self) -> None:
        instance = Instance(
            name="small",
            profits=((1, 9), (9, 1)),
            resources=((1, 1), (1, 1)),
            capacities=(2, 2),
            reference_value=10,
            minimize_reference_value=2,
        )

        assignment, cost = solve_instance(
            instance,
            population_size=4,
            generations=2,
            runs=1,
            seed=7,
            minimize=True,
        )

        self.assertEqual(cost, 2)
        self.assertTrue(score(instance, assignment)[2])

        output = StringIO()
        with redirect_stdout(output):
            print_solution(
                instance,
                assignment,
                cost,
                minimize=True,
                runtime_seconds=0.125,
            )
        self.assertIn("small: cost=2", output.getvalue())
        self.assertIn("gap to reference: 0.00%", output.getvalue())
        self.assertIn("runtime=0.125 seconds", output.getvalue())


if __name__ == "__main__":
    unittest.main()

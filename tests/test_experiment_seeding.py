import unittest

from experiment_seeding import derive_trial_seed


class ExperimentSeedTests(unittest.TestCase):
    BASE_ARGUMENTS = {
        "global_seed": 1234,
        "image_name": "kodim01.png",
        "scenario_name": "substitution_only",
        "redundancy": 3.0,
        "sub_rate": 0.003,
        "loss_rate": 0.0,
        "run_index": 0,
    }

    def test_same_trial_identity_produces_same_seed(self) -> None:
        first = derive_trial_seed(**self.BASE_ARGUMENTS)
        second = derive_trial_seed(**self.BASE_ARGUMENTS)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first, 0)
        self.assertLess(first, 2**64)

    def test_each_identity_component_changes_seed(self) -> None:
        original = derive_trial_seed(**self.BASE_ARGUMENTS)
        alternatives = {
            "global_seed": 1235,
            "image_name": "kodim02.png",
            "scenario_name": "combined",
            "redundancy": 2.5,
            "sub_rate": 0.004,
            "loss_rate": 0.1,
            "run_index": 1,
        }

        derived = set()
        for key, value in alternatives.items():
            arguments = dict(self.BASE_ARGUMENTS)
            arguments[key] = value
            seed = derive_trial_seed(**arguments)
            self.assertNotEqual(seed, original, msg=f"Seed se nije promijenio za {key}")
            derived.add(seed)

        self.assertEqual(len(derived), len(alternatives))

    def test_repetition_seeds_are_unique(self) -> None:
        seeds = {
            derive_trial_seed(**{**self.BASE_ARGUMENTS, "run_index": run_index})
            for run_index in range(1_000)
        }
        self.assertEqual(len(seeds), 1_000)


if __name__ == "__main__":
    unittest.main()

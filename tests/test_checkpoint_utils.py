import json
import tempfile
import unittest
from pathlib import Path

try:
    import pandas  # noqa: F401
except ModuleNotFoundError:
    PANDAS_AVAILABLE = False
else:
    PANDAS_AVAILABLE = True
    from checkpoint_utils import (
        append_checkpoint,
        atomic_write_json,
        load_checkpoint,
        validate_resume_config,
    )


@unittest.skipUnless(PANDAS_AVAILABLE, "pandas nije instaliran u test okruzenju")
class CheckpointTests(unittest.TestCase):
    def test_append_and_resume_preserve_large_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.csv"
            first_seed = 2**63 + 123
            second_seed = 2**64 - 2
            self.assertEqual(append_checkpoint([{"run_seed": first_seed}], path), 1)
            self.assertEqual(append_checkpoint([{"run_seed": second_seed}], path), 2)
            loaded = load_checkpoint(path)
            self.assertEqual([int(value) for value in loaded["run_seed"]], [
                first_seed,
                second_seed,
            ])

    def test_duplicate_seed_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.csv"
            append_checkpoint([{"run_seed": 7}], path)
            with self.assertRaises(ValueError):
                append_checkpoint([{"run_seed": 7}], path)

    def test_resume_config_ignores_only_checkpoint_frequency(self) -> None:
        validate_resume_config(
            {"quality": 3, "checkpoint_every": 10},
            {"quality": 3, "checkpoint_every": 50},
        )
        with self.assertRaises(ValueError):
            validate_resume_config({"quality": 3}, {"quality": 4})

    def test_resume_config_error_reports_differences(self) -> None:
        with self.assertRaisesRegex(
            ValueError, r"quality: checkpoint=3, trenutno=4"
        ):
            validate_resume_config({"quality": 3}, {"quality": 4})

    def test_resume_config_accepts_json_list_tuple_round_trip(self) -> None:
        current = {
            "redundancies": (3.0,),
            "combined_points": ((0.003, 0.1),),
        }
        loaded_from_json = json.loads(json.dumps(current))
        validate_resume_config(loaded_from_json, current)

    def test_atomic_json_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            atomic_write_json({"runs": 10}, path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"runs": 10})


if __name__ == "__main__":
    unittest.main()

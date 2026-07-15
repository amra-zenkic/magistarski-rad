# Intelligent image encoding and synthetic DNA storage

Experimental pipeline for evaluating learned image compression and archival
storage using a simulated DNA Fountain codec.

## Automated tests

The test suite covers the core DNA codec, CRC validation, biological sequence
constraints, Fountain round trips, CompressAI bitstream serialization, malformed
input handling, and deterministic Monte Carlo seed generation. It does not
download neural-network weights or run the full Kodak experiment.

Run all tests from the project root with the virtual environment:

```bash
venv/bin/python -m unittest discover -s tests -v
```

Alternatively, if the project dependencies are available in the active Python
environment:

```bash
python3 -m unittest discover -s tests -v
```

A successful run ends with output similar to:

```text
Ran 23 tests

OK
```

Run an individual test module with:

```bash
python3 -m unittest tests.test_dna_codec -v
python3 -m unittest tests.test_compressai_bitstream -v
python3 -m unittest tests.test_experiment_seeding -v
```

The tests are intentionally lightweight and use Python's built-in `unittest`
framework, so `pytest` is not required.

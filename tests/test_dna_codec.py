import random
import unittest

from dna_codec import (
    DNAEncodingMetadata,
    OLIGO_BASES,
    bytes_to_dna,
    crc16_ccitt,
    decode_from_dna,
    dna_to_bytes,
    encode_to_dna,
    gc_content,
    max_homopolymer_run,
    theoretical_oligo_survival_probability,
    validate_oligo,
)


class DNAAlphabetTests(unittest.TestCase):
    def test_bytes_dna_round_trip(self) -> None:
        data = bytes(range(256))
        dna = bytes_to_dna(data)

        self.assertEqual(len(dna), len(data) * 4)
        self.assertEqual(dna_to_bytes(dna), data)

    def test_dna_to_bytes_rejects_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            dna_to_bytes("ATNX")
        with self.assertRaises(ValueError):
            dna_to_bytes("ATC")

    def test_crc16_ccitt_known_vector(self) -> None:
        # Standard CRC-16/CCITT-FALSE check value.
        self.assertEqual(crc16_ccitt(b"123456789"), 0x29B1)

    def test_gc_and_homopolymer_helpers(self) -> None:
        self.assertEqual(gc_content("ATCG"), 0.5)
        self.assertEqual(max_homopolymer_run("ATCCCGTA"), 3)
        self.assertEqual(max_homopolymer_run(""), 0)


class DNAFountainTests(unittest.TestCase):
    # Fixed reference payload also used by dna_codec.py's standalone smoke test.
    DATA = random.Random(1234).randbytes(2_000)

    @classmethod
    def setUpClass(cls) -> None:
        cls.oligos, cls.metadata = encode_to_dna(
            cls.DATA, redundancy=3.0, verbose=False
        )

    def test_clean_fountain_round_trip_with_padding(self) -> None:
        result = decode_from_dna(self.oligos, self.metadata, verbose=False)

        self.assertTrue(result.success)
        self.assertEqual(result.data, self.DATA)
        self.assertTrue(result.stats.hash_ok)
        self.assertEqual(result.stats.recovered_bytes, len(self.DATA))
        self.assertGreater(self.metadata.padding_bytes, 0)

    def test_encoding_is_deterministic(self) -> None:
        second_oligos, second_metadata = encode_to_dna(
            self.DATA, redundancy=3.0, verbose=False
        )

        self.assertEqual(second_oligos, self.oligos)
        self.assertEqual(second_metadata.to_dict(), self.metadata.to_dict())

    def test_generated_oligos_satisfy_constraints(self) -> None:
        self.assertTrue(self.oligos)
        for oligo in self.oligos:
            self.assertEqual(len(oligo), OLIGO_BASES)
            self.assertEqual(validate_oligo(oligo), (True, None))

    def test_degree_histograms_match_encoder_totals(self) -> None:
        self.assertEqual(
            sum(self.metadata.attempted_degree_counts.values()),
            self.metadata.attempted_seeds,
        )
        self.assertEqual(
            sum(self.metadata.accepted_degree_counts.values()),
            self.metadata.generated_oligos,
        )
        self.assertTrue(
            set(self.metadata.accepted_degree_counts)
            <= set(self.metadata.attempted_degree_counts)
        )

    def test_single_base_corruption_is_rejected_by_crc(self) -> None:
        alternatives = {"A": "T", "T": "C", "C": "G", "G": "A"}
        corrupted = [alternatives[oligo[0]] + oligo[1:] for oligo in self.oligos]
        result = decode_from_dna(corrupted, self.metadata, verbose=False)

        self.assertFalse(result.success)
        self.assertIsNone(result.data)
        self.assertEqual(result.stats.discarded_checksum, len(corrupted))
        self.assertEqual(result.stats.valid_oligos, 0)

    def test_total_oligo_loss_fails_cleanly(self) -> None:
        result = decode_from_dna([], self.metadata, verbose=False)

        self.assertFalse(result.success)
        self.assertIsNone(result.data)
        self.assertEqual(result.stats.decoded_chunks, 0)
        self.assertEqual(result.stats.total_oligos, 0)

    def test_invalid_oligos_are_counted_by_reason(self) -> None:
        result = decode_from_dna(
            ["A" * (OLIGO_BASES - 1), "N" * OLIGO_BASES],
            self.metadata,
            verbose=False,
        )

        self.assertEqual(result.stats.discarded_length, 1)
        self.assertEqual(result.stats.discarded_invalid_base, 1)

    def test_metadata_json_round_trip(self) -> None:
        recovered = DNAEncodingMetadata.from_json(self.metadata.to_json())
        self.assertEqual(recovered, self.metadata)

    def test_invalid_encoder_arguments_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            encode_to_dna(b"", verbose=False)
        with self.assertRaises(ValueError):
            encode_to_dna(b"data", redundancy=0.99, verbose=False)

    def test_theoretical_survival_probability_boundaries(self) -> None:
        self.assertEqual(theoretical_oligo_survival_probability(0.0), 1.0)
        self.assertEqual(theoretical_oligo_survival_probability(1.0), 0.0)
        with self.assertRaises(ValueError):
            theoretical_oligo_survival_probability(-0.01)


if __name__ == "__main__":
    unittest.main()

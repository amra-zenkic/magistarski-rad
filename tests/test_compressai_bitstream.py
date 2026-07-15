import struct
import unittest

from compressai_bitstream import (
    SERIALIZATION_MAGIC,
    deserialize_compressai_bitstream,
    serialize_compressai_bitstream,
)


class CompressAIBitstreamTests(unittest.TestCase):
    def setUp(self) -> None:
        self.compressed = {
            "strings": [[b"first-stream"], (b"second-stream", b"")],
            "shape": (32, 48),
        }
        self.encoded = serialize_compressai_bitstream(
            self.compressed, codec_name="minnen2018", quality=3
        )

    def test_nested_stream_structure_round_trip(self) -> None:
        decoded = deserialize_compressai_bitstream(self.encoded)

        self.assertEqual(decoded["strings"], self.compressed["strings"])
        self.assertEqual(decoded["shape"], self.compressed["shape"])
        self.assertEqual(decoded["codec_name"], "minnen2018")
        self.assertEqual(decoded["quality"], 3)

    def test_serialization_is_deterministic(self) -> None:
        second = serialize_compressai_bitstream(
            self.compressed, codec_name="minnen2018", quality=3
        )
        self.assertEqual(second, self.encoded)

    def test_rejects_short_or_wrong_magic(self) -> None:
        with self.assertRaises(ValueError):
            deserialize_compressai_bitstream(b"short")
        with self.assertRaises(ValueError):
            deserialize_compressai_bitstream(b"NOPE" + self.encoded[4:])

    def test_rejects_header_outside_bitstream(self) -> None:
        malformed = SERIALIZATION_MAGIC + struct.pack(">Q", 10_000) + b"{}"
        with self.assertRaises(ValueError):
            deserialize_compressai_bitstream(malformed)

    def test_rejects_truncated_stream_body(self) -> None:
        with self.assertRaises(ValueError):
            deserialize_compressai_bitstream(self.encoded[:-1])

    def test_rejects_trailing_bytes(self) -> None:
        with self.assertRaises(ValueError):
            deserialize_compressai_bitstream(self.encoded + b"unexpected")

    def test_rejects_unsupported_stream_structure(self) -> None:
        with self.assertRaises(TypeError):
            serialize_compressai_bitstream(
                {"strings": {"unsupported": b"stream"}, "shape": (1, 1)},
                codec_name="test",
                quality=1,
            )


if __name__ == "__main__":
    unittest.main()

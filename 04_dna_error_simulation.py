"""
04_dna_error_simulation.py

End-to-end simulacija otpornosti DNA-storage sistema na greške.

Ovaj fajl koristi:
    - Minnen2018 kompresijski model
    - custom serijalizaciju CompressAI bitstreama
    - DNA Fountain kodek iz dna_codec.py
    - CRC-16 validaciju oligo-sekvenci
    - SHA-256 provjeru potpunog bitstreama
    - simulaciju supstitucija i gubitka oliga
    - Monte Carlo evaluaciju

Cilj:
    Analizirati koliko je sistem otporan na DNA greške nakon što je slika
    komprimirana AI kompresijom i pohranjena kroz DNA Fountain kodiranje.

Važna metodološka razlika u odnosu na raniju verziju:
    Neuspješna rekonstrukcija se više ne predstavlja kao PSNR=0.
    Umjesto toga eksplicitno se bilježi:
        - dna_decode_success
        - bitstream_hash_ok
        - decompress_success
        - end_to_end_success
        - psnr_recovered samo ako je rekonstrukcija zaista uspjela

Glavni izlazi:
    results/error_simulation_per_run.csv
        Detaljni rezultati za svaku sliku, svaki seed i svaki scenario.

    results/error_simulation_per_image.csv
        Stopa uspjeha i 95% Wilson interval za svaku pojedinačnu sliku.

    results/error_simulation_summary.csv
        Agregirani rezultati po scenariju, sub_rate, loss_rate i redundanciji.

    results/dna_storage_overhead.csv
        Trošak redundancije, framing-a, filtriranja i ukupnog broja baza.

    results/dna_degree_analysis.csv
        Teorijska, pokušana i prihvaćena distribucija stepena dropleta.

    results/error_simulation.csv
        Kompatibilni sažetak za starije plotting skripte:
        substitution_only + redundancy=3.0.

Primjeri pokretanja:
    Potpuni eksperiment sa podrazumijevanim postavkama:
        python 04_dna_error_simulation.py

    Brza provjera bez izmjene izvornog koda:
        python 04_dna_error_simulation.py --max-images 3 --runs 3 \
            --redundancies 3.0 --device cpu --results-dir results/quick
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from compressai.zoo import mbt2018

from experiment_seeding import derive_trial_seed
from statistics_utils import wilson_interval
from checkpoint_utils import (
    append_checkpoint,
    atomic_write_json,
    load_checkpoint,
    validate_resume_config,
)


# ============================================================
# 1. Import DNA kodeka
# ============================================================

from dna_codec import (
    NUCLEOTIDES,
    OLIGO_BASES,
    PAYLOAD_BYTES,
    decode_from_dna,
    encode_to_dna,
    robust_soliton_distribution,
    theoretical_oligo_survival_probability,
)


# ============================================================
# 2. Globalne postavke eksperimenta
# ============================================================

RANDOM_SEED = 1234

# Minnen2018 quality 3 je odabran na osnovu kompresijskog eksperimenta:
# dobar PSNR i MS-SSIM uz mali BPP.
MODEL_NAME = "minnen2018"
QUALITY = 3

# Podrazumijevane vrijednosti; sve se mogu promijeniti kroz CLI.
REDUNDANCIES = [2.0, 2.5, 3.0]

# Broj Monte Carlo ponavljanja po kombinaciji parametara.
N_RUNS = 10

# Broj novih trialova izmedju atomskih checkpoint zapisa.
CHECKPOINT_EVERY = 25

# Supstitucija po bazi.
# sub_rate = 0.003 znači da svaka baza ima 0.3% vjerovatnoće da bude zamijenjena.
SUBSTITUTION_RATES = [
    0.0,
    0.0005,
    0.001,
    0.002,
    0.003,
    0.004,
    0.005,
    0.008,
    0.010,
]

# Gubitak cijelog oliga.
# loss_rate = 0.1 znači da se 10% oliga nasumično izgubi prije dekodiranja.
LOSS_RATES = [
    0.0,
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
]

# Kombinovani scenarij ne mora biti ogroman.
# Ove tačke su dovoljne da pokažu kombinovani uticaj supstitucija i gubitka oliga.
COMBINED_POINTS = [
    (0.001, 0.10),
    (0.002, 0.10),
    (0.003, 0.10),
    (0.003, 0.20),
    (0.004, 0.10),
    (0.005, 0.10),
]

# None koristi sve Kodak slike; --max-images ograničava brze CLI testove.
MAX_IMAGES: int | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    """Potpuna, serijalizabilna konfiguracija jednog eksperimenta."""

    kodak_dir: Path
    results_dir: Path
    device: str
    model_name: str
    quality: int
    global_seed: int
    n_runs: int
    max_images: int | None
    redundancies: tuple[float, ...]
    substitution_rates: tuple[float, ...]
    loss_rates: tuple[float, ...]
    combined_points: tuple[tuple[float, float], ...]
    checkpoint_every: int

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["kodak_dir"] = str(self.kodak_dir)
        result["results_dir"] = str(self.results_dir)
        return result


def parse_combined_point(value: str) -> tuple[float, float]:
    """Parses a CLI value in the form SUB_RATE,LOSS_RATE."""
    try:
        sub_rate_text, loss_rate_text = value.split(",", maxsplit=1)
        point = (float(sub_rate_text), float(loss_rate_text))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Kombinovana tačka mora imati format SUB_RATE,LOSS_RATE."
        ) from exc
    if any(rate < 0.0 or rate > 1.0 for rate in point):
        raise argparse.ArgumentTypeError("Stope moraju biti u intervalu [0, 1].")
    return point


def parse_args(argv: list[str] | None = None) -> ExperimentConfig:
    default_device = os.environ.get(
        "EVAL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
    )
    parser = argparse.ArgumentParser(
        description="Monte Carlo simulacija AI kompresije i DNA Fountain storage-a."
    )
    parser.add_argument("--kodak-dir", type=Path, default=Path("kodak"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--device", default=default_device, choices=("cpu", "cuda", "mps"))
    parser.add_argument("--quality", type=int, default=QUALITY)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, dest="global_seed")
    parser.add_argument("--runs", type=int, default=N_RUNS, dest="n_runs")
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY)
    parser.add_argument("--max-images", type=int, default=MAX_IMAGES)
    parser.add_argument("--redundancies", type=float, nargs="+", default=REDUNDANCIES)
    parser.add_argument(
        "--substitution-rates", type=float, nargs="+", default=SUBSTITUTION_RATES
    )
    parser.add_argument("--loss-rates", type=float, nargs="+", default=LOSS_RATES)
    parser.add_argument(
        "--combined-points",
        type=parse_combined_point,
        nargs="+",
        default=COMBINED_POINTS,
        metavar="SUB_RATE,LOSS_RATE",
    )
    args = parser.parse_args(argv)

    if args.n_runs <= 0:
        parser.error("--runs mora biti pozitivan.")
    if args.checkpoint_every <= 0:
        parser.error("--checkpoint-every mora biti pozitivan.")
    if args.max_images is not None and args.max_images <= 0:
        parser.error("--max-images mora biti pozitivan.")
    if not 1 <= args.quality <= 8:
        parser.error("--quality mora biti između 1 i 8.")
    if any(value < 1.0 for value in args.redundancies):
        parser.error("Sve redundancije moraju biti >= 1.0.")
    for name, values in (
        ("--substitution-rates", args.substitution_rates),
        ("--loss-rates", args.loss_rates),
    ):
        if any(value < 0.0 or value > 1.0 for value in values):
            parser.error(f"Sve vrijednosti za {name} moraju biti u intervalu [0, 1].")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA je izabrana, ali nije dostupna.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS je izabran, ali nije dostupan.")

    return ExperimentConfig(
        kodak_dir=args.kodak_dir,
        results_dir=args.results_dir,
        device=args.device,
        model_name=MODEL_NAME,
        quality=args.quality,
        global_seed=args.global_seed,
        n_runs=args.n_runs,
        max_images=args.max_images,
        redundancies=tuple(args.redundancies),
        substitution_rates=tuple(args.substitution_rates),
        loss_rates=tuple(args.loss_rates),
        combined_points=tuple(args.combined_points),
        checkpoint_every=args.checkpoint_every,
    )


# ============================================================
# 3. Reproducibilnost
# ============================================================

def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    """
    Postavlja seed vrijednosti radi ponovljivosti eksperimenata.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ============================================================
# 4. Serijalizacija CompressAI bitstreama
# ============================================================

"""
Za DNA storage nije idealno koristiti pickle, jer pickle zavisi od Python
okruženja. Zato ovdje pravimo jednostavan binarni format.

Format:

    MAGIC | header_len | header_json | raw_stream_bytes

MAGIC:
    4 bajta: b"CAI1"

header_len:
    8 bajtova unsigned integer, big-endian

header_json:
    JSON koji sadrži:
        - codec name
        - quality
        - shape
        - strukturu compressed["strings"]
        - dužine pojedinačnih streamova

raw_stream_bytes:
    svi entropy-coded streamovi spojeni jedan za drugim

Ovo je bolje za magistarski rad jer tačno znamo šta ulazi u DNA Fountain.
"""

SERIALIZATION_MAGIC = b"CAI1"


def _replace_bytes_with_indices(obj: Any, streams: list[bytes]) -> Any:
    """
    Rekurzivno prolazi kroz strukturu i svaki bytes objekat zamjenjuje
    indeksom u listi streamova.

    CompressAI compressed["strings"] obično izgleda kao nested lista:
        [[b"..."], [b"..."]]

    Ova funkcija čuva tu strukturu, ali izdvaja stvarne bajtove.
    """
    if isinstance(obj, (bytes, bytearray)):
        index = len(streams)
        streams.append(bytes(obj))
        return {"__bytes_index__": index}

    if isinstance(obj, list):
        return [
            _replace_bytes_with_indices(item, streams)
            for item in obj
        ]

    if isinstance(obj, tuple):
        return {
            "__tuple__": [
                _replace_bytes_with_indices(item, streams)
                for item in obj
            ]
        }

    raise TypeError(f"Nepodržan tip u CompressAI strings strukturi: {type(obj)}")


def _restore_bytes_from_indices(obj: Any, streams: list[bytes]) -> Any:
    """
    Inverzna funkcija od _replace_bytes_with_indices().
    Vraća originalnu nested strukturu koju model.decompress() očekuje.
    """
    if isinstance(obj, dict) and "__bytes_index__" in obj:
        return streams[obj["__bytes_index__"]]

    if isinstance(obj, dict) and "__tuple__" in obj:
        return tuple(
            _restore_bytes_from_indices(item, streams)
            for item in obj["__tuple__"]
        )

    if isinstance(obj, list):
        return [
            _restore_bytes_from_indices(item, streams)
            for item in obj
        ]

    raise TypeError(f"Nepodržana struktura pri deserijalizaciji: {type(obj)}")


def serialize_compressai_bitstream(
    compressed: dict[str, Any],
    codec_name: str,
    quality: int,
) -> bytes:
    """
    Serijalizuje CompressAI rezultat kompresije u jedan bajtovski niz.

    Taj niz je ono što se šalje u DNA Fountain encoder.
    """
    streams: list[bytes] = []

    structure = _replace_bytes_with_indices(
        compressed["strings"],
        streams
    )

    stream_lengths = [len(stream) for stream in streams]

    header = {
        "codec_name": codec_name,
        "quality": quality,
        "shape": list(compressed["shape"]),
        "strings_structure": structure,
        "stream_lengths": stream_lengths,
        "num_streams": len(streams),
    }

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_len = len(header_bytes)

    body = b"".join(streams)

    return (
        SERIALIZATION_MAGIC
        + struct.pack(">Q", header_len)
        + header_bytes
        + body
    )


def deserialize_compressai_bitstream(data: bytes) -> dict[str, Any]:
    """
    Deserijalizuje bajtovski niz nazad u CompressAI format:

        {
            "strings": ...,
            "shape": ...
        }

    Ako je bitstream korumpiran, funkcija baca izuzetak.
    """
    if len(data) < 12:
        raise ValueError("Bitstream je prekratak.")

    magic = data[:4]

    if magic != SERIALIZATION_MAGIC:
        raise ValueError("Neispravan magic header. Bitstream nije CAI1 format.")

    header_len = struct.unpack(">Q", data[4:12])[0]

    header_start = 12
    header_end = header_start + header_len

    if header_end > len(data):
        raise ValueError("Header izlazi izvan granica bitstreama.")

    header = json.loads(data[header_start:header_end].decode("utf-8"))

    stream_lengths = header["stream_lengths"]
    body = data[header_end:]

    streams: list[bytes] = []
    offset = 0

    for length in stream_lengths:
        end = offset + length

        if end > len(body):
            raise ValueError("Stream izlazi izvan granica bitstreama.")

        streams.append(body[offset:end])
        offset = end

    if offset != len(body):
        raise ValueError("Bitstream sadrži višak bajtova nakon streamova.")

    strings = _restore_bytes_from_indices(
        header["strings_structure"],
        streams
    )

    return {
        "strings": strings,
        "shape": tuple(header["shape"]),
        "codec_name": header["codec_name"],
        "quality": header["quality"],
    }


# ============================================================
# 5. Pomoćne funkcije za slike i metrike
# ============================================================

TO_TENSOR = transforms.ToTensor()


def get_kodak_images(kodak_dir: Path, max_images: int | None) -> list[Path]:
    """
    Učitava listu Kodak PNG slika.
    """
    if not kodak_dir.exists():
        raise FileNotFoundError(
            f"Folder '{kodak_dir}' ne postoji. "
            "Prvo pokreni 01_download_kodak.py."
        )

    images = sorted(kodak_dir.glob("*.png"))

    if max_images is not None:
        images = images[:max_images]

    if not images:
        raise FileNotFoundError("Nema PNG slika u Kodak folderu.")

    print(f"Broj slika za eksperiment: {len(images)}")

    return images


def load_image_tensor(
    img_path: Path, device: torch.device
) -> tuple[Image.Image, torch.Tensor]:
    """
    Učitava sliku kao RGB PIL sliku i PyTorch tenzor.
    """
    img = Image.open(img_path).convert("RGB")
    x = TO_TENSOR(img).unsqueeze(0).to(device)
    return img, x


def calc_psnr(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    """
    Računa PSNR za slike u opsegu [0, 1].
    """
    mse = torch.mean((original - reconstructed) ** 2).item()

    if mse == 0:
        return 100.0

    return -10.0 * math.log10(mse)


# ============================================================
# 6. Simulacija DNA grešaka
# ============================================================

@dataclass
class ErrorStats:
    """
    Statistika simuliranih grešaka prije DNA dekodiranja.
    """
    input_oligos: int
    output_oligos: int

    substitutions: int
    substituted_oligos: int

    lost_oligos: int


def introduce_substitutions(
    oligos: list[str],
    sub_rate: float,
    seed: int,
) -> tuple[list[str], int, int]:
    """
    Simulira supstitucijske greške u DNA oligo-sekvencama.

    sub_rate:
        Vjerovatnoća supstitucije po pojedinačnoj bazi.

    Za svaku bazu nezavisno biramo da li će biti zamijenjena.
    Ako se zamjena desi, nova baza se bira iz preostale tri baze.

    Vraća:
        - listu oliga nakon supstitucija
        - ukupan broj supstituisanih baza
        - broj oliga koji su imali barem jednu supstituciju
    """
    if not (0.0 <= sub_rate <= 1.0):
        raise ValueError("sub_rate mora biti u intervalu [0, 1].")

    rng = random.Random(seed)

    mutated_oligos: list[str] = []
    total_substitutions = 0
    substituted_oligos = 0

    for oligo in oligos:
        new_bases = []
        changed = False

        for base in oligo:
            if rng.random() < sub_rate:
                alternatives = [b for b in NUCLEOTIDES if b != base]
                new_bases.append(rng.choice(alternatives))
                total_substitutions += 1
                changed = True
            else:
                new_bases.append(base)

        if changed:
            substituted_oligos += 1

        mutated_oligos.append("".join(new_bases))

    return mutated_oligos, total_substitutions, substituted_oligos


def apply_oligo_loss(
    oligos: list[str],
    loss_rate: float,
    seed: int,
) -> tuple[list[str], int]:
    """
    Simulira gubitak cijelih oligo-sekvenci.

    loss_rate:
        Vjerovatnoća da se pojedinačni oligo izgubi prije dekodiranja.

    Ovo modelira dropout / nedostupnost oliga nakon sinteze, pohrane
    ili sekvenciranja.
    """
    if not (0.0 <= loss_rate <= 1.0):
        raise ValueError("loss_rate mora biti u intervalu [0, 1].")

    rng = random.Random(seed)

    kept: list[str] = []
    lost = 0

    for oligo in oligos:
        if rng.random() < loss_rate:
            lost += 1
        else:
            kept.append(oligo)

    return kept, lost


def simulate_dna_channel(
    oligos: list[str],
    sub_rate: float,
    loss_rate: float,
    seed: int,
) -> tuple[list[str], ErrorStats]:
    """
    Primjenjuje simulirani DNA kanal.

    Redoslijed:
        1. Supstitucije unutar oligo-sekvenci.
        2. Gubitak cijelih oliga.

    Redoslijed je metodološki prihvatljiv za simulaciju jer se checksum
    validacija dešava tek nakon prijema sekvenci.
    """
    after_sub, substitutions, substituted_oligos = introduce_substitutions(
        oligos,
        sub_rate=sub_rate,
        seed=seed,
    )

    after_loss, lost_oligos = apply_oligo_loss(
        after_sub,
        loss_rate=loss_rate,
        seed=seed + 10_000,
    )

    stats = ErrorStats(
        input_oligos=len(oligos),
        output_oligos=len(after_loss),
        substitutions=substitutions,
        substituted_oligos=substituted_oligos,
        lost_oligos=lost_oligos,
    )

    return after_loss, stats


# ============================================================
# 7. Priprema CompressAI modela i komprimiranih slika
# ============================================================

def build_model(quality: int, device: torch.device) -> torch.nn.Module:
    """
    Učitava Minnen2018 pretrained model i priprema ga za compress/decompress.
    """
    model = mbt2018(quality=quality, pretrained=True)
    model = model.to(device).eval()

    try:
        model.update(force=True)
    except TypeError:
        model.update()

    return model


@dataclass
class PreparedImage:
    """
    Svi podaci koji su potrebni da se jedna slika više puta testira
    kroz DNA kanal bez ponovnog pokretanja AI kompresije.
    """
    image_name: str
    width: int
    height: int
    num_pixels: int

    x_original: torch.Tensor

    compressed_bytes: bytes
    compressed_sha256: str
    compressed_len: int

    psnr_clean: float

    codec_name: str
    quality: int


@dataclass
class PreparedDNA:
    """
    DNA kodiranje jedne komprimirane slike za određenu redundanciju.
    """
    image: PreparedImage
    redundancy: float
    oligos: list[str]
    metadata: Any


def prepare_images(
    model: torch.nn.Module,
    image_paths: list[Path],
    config: ExperimentConfig,
    device: torch.device,
) -> list[PreparedImage]:
    """
    Komprimira svaku Kodak sliku samo jednom.

    Time se ubrzava eksperiment jer kasnije za različite sub_rate/loss_rate
    vrijednosti ponavljamo samo DNA kanal i dekodiranje, a ne i AI kompresiju.
    """
    prepared: list[PreparedImage] = []

    print("\n" + "=" * 70)
    print("Priprema Minnen2018 komprimiranih bitstreamova")
    print("=" * 70)

    for idx, img_path in enumerate(image_paths, start=1):
        print(f"[{idx}/{len(image_paths)}] {img_path.name}")

        img, x = load_image_tensor(img_path, device)
        width, height = img.size
        num_pixels = width * height

        with torch.no_grad():
            compressed = model.compress(x)

        compressed_bytes = serialize_compressai_bitstream(
            compressed,
            codec_name=config.model_name,
            quality=config.quality,
        )

        compressed_sha256 = hashlib.sha256(compressed_bytes).hexdigest()

        # Provjera da custom serijalizacija zaista omogućava rekonstrukciju.
        recovered_compressed = deserialize_compressai_bitstream(compressed_bytes)

        with torch.no_grad():
            x_hat_clean = model.decompress(
                recovered_compressed["strings"],
                recovered_compressed["shape"],
            )["x_hat"].clamp(0, 1)

        psnr_clean = calc_psnr(x, x_hat_clean)

        prepared.append(
            PreparedImage(
                image_name=img_path.name,
                width=width,
                height=height,
                num_pixels=num_pixels,

                x_original=x.detach().cpu(),

                compressed_bytes=compressed_bytes,
                compressed_sha256=compressed_sha256,
                compressed_len=len(compressed_bytes),

                psnr_clean=psnr_clean,

                codec_name=config.model_name,
                quality=config.quality,
            )
        )

        print(
            f"    compressed={len(compressed_bytes)} B | "
            f"PSNR_clean={psnr_clean:.2f} dB"
        )

    return prepared


def prepare_dna_for_images(
    prepared_images: list[PreparedImage],
    redundancies: list[float],
) -> list[PreparedDNA]:
    """
    DNA Fountain enkodiranje za svaku sliku i svaku redundanciju.
    """
    prepared_dna: list[PreparedDNA] = []

    print("\n" + "=" * 70)
    print("DNA Fountain enkodiranje komprimiranih bitstreamova")
    print("=" * 70)

    for image in prepared_images:
        for redundancy in redundancies:
            print(f"{image.image_name} | redundancy={redundancy:.1f}x")

            oligos, metadata = encode_to_dna(
                image.compressed_bytes,
                redundancy=redundancy,
                verbose=False,
            )

            prepared_dna.append(
                PreparedDNA(
                    image=image,
                    redundancy=redundancy,
                    oligos=oligos,
                    metadata=metadata,
                )
            )

            acceptance_rate = metadata.generated_oligos / metadata.attempted_seeds

            print(
                f"    chunks={metadata.num_chunks} | "
                f"oligos={metadata.generated_oligos} | "
                f"attempts={metadata.attempted_seeds} | "
                f"acceptance={acceptance_rate:.3f}"
            )

    return prepared_dna


def create_degree_analysis(prepared_dna: list[PreparedDNA]) -> pd.DataFrame:
    """Compares theoretical, attempted, and accepted Fountain degree distributions."""
    rows: list[dict[str, Any]] = []
    for item in prepared_dna:
        metadata = item.metadata
        theoretical = robust_soliton_distribution(
            metadata.num_chunks, metadata.soliton_c, metadata.soliton_delta
        )
        for degree, theoretical_probability in enumerate(theoretical, start=1):
            key = str(degree)
            attempted_count = metadata.attempted_degree_counts.get(key, 0)
            accepted_count = metadata.accepted_degree_counts.get(key, 0)
            attempted_fraction = attempted_count / metadata.attempted_seeds
            accepted_fraction = accepted_count / metadata.generated_oligos
            rows.append({
                "image": item.image.image_name,
                "redundancy": item.redundancy,
                "num_chunks": metadata.num_chunks,
                "degree": degree,
                "theoretical_probability": theoretical_probability,
                "attempted_count": attempted_count,
                "attempted_fraction": attempted_fraction,
                "accepted_count": accepted_count,
                "accepted_fraction": accepted_fraction,
                "acceptance_rate_for_degree": (
                    accepted_count / attempted_count if attempted_count else np.nan
                ),
                "accepted_minus_theoretical": (
                    accepted_fraction - theoretical_probability
                ),
            })

    result = pd.DataFrame(rows)
    numeric_columns = result.select_dtypes(include=[np.number]).columns
    result[numeric_columns] = result[numeric_columns].round(8)
    return result.sort_values(["image", "redundancy", "degree"])


def create_storage_overhead_analysis(
    prepared_dna: list[PreparedDNA], degree_analysis: pd.DataFrame
) -> pd.DataFrame:
    """Calculates coding, framing, filtering, and synthesis overhead per DNA pool."""
    rows: list[dict[str, Any]] = []
    for item in prepared_dna:
        metadata = item.metadata
        degree_rows = degree_analysis[
            (degree_analysis["image"] == item.image.image_name)
            & (degree_analysis["redundancy"] == item.redundancy)
        ]
        attempted_tv_distance = 0.5 * (
            degree_rows["attempted_fraction"]
            - degree_rows["theoretical_probability"]
        ).abs().sum()
        accepted_tv_distance = 0.5 * (
            degree_rows["accepted_fraction"]
            - degree_rows["theoretical_probability"]
        ).abs().sum()

        useful_bits = metadata.original_data_len * 8
        padded_source_bytes = metadata.num_chunks * metadata.payload_bytes
        total_synthesized_bases = metadata.generated_oligos * metadata.oligo_bases
        total_frame_capacity_bits = total_synthesized_bases * 2
        payload_capacity_bytes = metadata.generated_oligos * metadata.payload_bytes
        rejected_total = (
            metadata.rejected_gc
            + metadata.rejected_homopolymer
            + metadata.rejected_other
        )

        attempted_degree_mean = sum(
            int(degree) * count
            for degree, count in metadata.attempted_degree_counts.items()
        ) / metadata.attempted_seeds
        accepted_degree_mean = sum(
            int(degree) * count
            for degree, count in metadata.accepted_degree_counts.items()
        ) / metadata.generated_oligos

        rows.append({
            "image": item.image.image_name,
            "redundancy": item.redundancy,
            "compressed_bytes": metadata.original_data_len,
            "useful_bits": useful_bits,
            "num_chunks": metadata.num_chunks,
            "payload_bytes_per_chunk": metadata.payload_bytes,
            "padding_bytes": metadata.padding_bytes,
            "padded_source_bytes": padded_source_bytes,
            "generated_oligos": metadata.generated_oligos,
            "attempted_candidates": metadata.attempted_seeds,
            "rejected_candidates": rejected_total,
            "candidate_acceptance_rate": (
                metadata.generated_oligos / metadata.attempted_seeds
            ),
            "rejected_gc": metadata.rejected_gc,
            "rejected_homopolymer": metadata.rejected_homopolymer,
            "rejected_other": metadata.rejected_other,
            "nominal_fountain_redundancy": (
                metadata.generated_oligos / metadata.num_chunks
            ),
            "payload_capacity_bytes": payload_capacity_bytes,
            "fountain_payload_overhead_ratio": (
                payload_capacity_bytes / padded_source_bytes
            ),
            "oligo_bases": metadata.oligo_bases,
            "index_bases_per_oligo": metadata.index_bits / 2,
            "checksum_bases_per_oligo": metadata.checksum_bits / 2,
            "payload_bases_per_oligo": metadata.payload_bits / 2,
            "framing_overhead_fraction": (
                (metadata.index_bits + metadata.checksum_bits)
                / (metadata.oligo_bases * 2)
            ),
            "total_synthesized_bases": total_synthesized_bases,
            "total_frame_capacity_bits": total_frame_capacity_bits,
            "useful_bits_per_nucleotide": useful_bits / total_synthesized_bases,
            "bases_per_compressed_byte": (
                total_synthesized_bases / metadata.original_data_len
            ),
            "physical_capacity_expansion_ratio": (
                total_frame_capacity_bits / useful_bits
            ),
            "attempted_degree_mean": attempted_degree_mean,
            "accepted_degree_mean": accepted_degree_mean,
            "attempted_degree1_fraction": (
                metadata.attempted_degree_counts.get("1", 0)
                / metadata.attempted_seeds
            ),
            "accepted_degree1_fraction": (
                metadata.accepted_degree_counts.get("1", 0)
                / metadata.generated_oligos
            ),
            "attempted_vs_theoretical_tv_distance": attempted_tv_distance,
            "accepted_vs_theoretical_tv_distance": accepted_tv_distance,
        })

    result = pd.DataFrame(rows)
    numeric_columns = result.select_dtypes(include=[np.number]).columns
    result[numeric_columns] = result[numeric_columns].round(8)
    return result.sort_values(["image", "redundancy"])


# ============================================================
# 8. Definicija eksperimentalnih scenarija
# ============================================================

@dataclass(frozen=True)
class Scenario:
    """
    Jedan eksperimentalni scenario.
    """
    name: str
    sub_rates: list[float]
    loss_rates: list[float]
    redundancies: list[float]


def build_scenarios(config: ExperimentConfig) -> list[tuple[str, float, float, float]]:
    """
    Vraća listu konkretnih kombinacija:
        scenario_name, redundancy, sub_rate, loss_rate

    Scenariji:
        1. substitution_only:
            Mijenja se stopa supstitucija, loss_rate=0.

        2. loss_only:
            Mijenja se stopa gubitka oliga, sub_rate=0.

        3. combined:
            Testira nekoliko kombinacija supstitucija i gubitka oliga.
    """
    combinations: list[tuple[str, float, float, float]] = []

    for redundancy in config.redundancies:
        for sub_rate in config.substitution_rates:
            combinations.append(
                ("substitution_only", redundancy, sub_rate, 0.0)
            )

    for redundancy in config.redundancies:
        for loss_rate in config.loss_rates:
            combinations.append(
                ("loss_only", redundancy, 0.0, loss_rate)
            )

    for redundancy in config.redundancies:
        for sub_rate, loss_rate in config.combined_points:
            combinations.append(
                ("combined", redundancy, sub_rate, loss_rate)
            )

    return combinations


# ============================================================
# 9. Jedan eksperimentalni prolaz
# ============================================================

def run_single_trial(
    model: torch.nn.Module,
    prepared_dna: PreparedDNA,
    scenario_name: str,
    sub_rate: float,
    loss_rate: float,
    run_index: int,
    run_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """
    Izvršava jedan Monte Carlo prolaz za jednu sliku i jedan skup parametara.

    Koraci:
        1. Uzimaju se već generisani DNA oligi.
        2. Simulira se DNA kanal: supstitucije + gubitak oliga.
        3. Dekoder odbacuje korumpirane olige kroz CRC-16.
        4. DNA Fountain pokušava rekonstruisati kompletan bitstream.
        5. SHA-256 potvrđuje da je rekonstruisani bitstream identičan.
        6. Ako je uspješno, CompressAI dekoder rekonstruiše sliku.
        7. Računa se PSNR rekonstruisane slike.
    """
    image = prepared_dna.image
    metadata = prepared_dna.metadata

    start_time = time.perf_counter()

    errored_oligos, error_stats = simulate_dna_channel(
        prepared_dna.oligos,
        sub_rate=sub_rate,
        loss_rate=loss_rate,
        seed=run_seed,
    )

    decode_result = decode_from_dna(
        errored_oligos,
        metadata,
        verbose=False,
    )

    dna_decode_success = decode_result.success
    decompress_success = False
    end_to_end_success = False

    psnr_recovered = np.nan
    degradation_db = np.nan
    error_message = ""

    if dna_decode_success and decode_result.data is not None:
        try:
            recovered_hash = hashlib.sha256(decode_result.data).hexdigest()

            if recovered_hash != image.compressed_sha256:
                raise ValueError("SHA-256 hash rekonstruisanog bitstreama nije ispravan.")

            recovered_compressed = deserialize_compressai_bitstream(decode_result.data)

            with torch.no_grad():
                x_hat = model.decompress(
                    recovered_compressed["strings"],
                    recovered_compressed["shape"],
                )["x_hat"].clamp(0, 1)

            x_original = image.x_original.to(device)
            psnr_recovered = calc_psnr(x_original, x_hat)

            degradation_db = image.psnr_clean - psnr_recovered
            decompress_success = True
            end_to_end_success = True

        except Exception as exc:
            error_message = str(exc)

    total_time = time.perf_counter() - start_time

    decode_stats = decode_result.stats

    survival_theory = theoretical_oligo_survival_probability(
        sub_rate=sub_rate,
        oligo_bases=OLIGO_BASES,
    )

    expected_valid_without_loss = metadata.generated_oligos * survival_theory
    expected_valid_with_loss = expected_valid_without_loss * (1.0 - loss_rate)

    acceptance_rate = metadata.generated_oligos / metadata.attempted_seeds

    return {
        "scenario": scenario_name,
        "image": image.image_name,
        "quality": image.quality,
        "codec": image.codec_name,

        "redundancy": prepared_dna.redundancy,
        "sub_rate": sub_rate,
        "sub_rate_pct": sub_rate * 100.0,
        "loss_rate": loss_rate,
        "loss_rate_pct": loss_rate * 100.0,
        "run_index": run_index,
        "run_seed": run_seed,

        # Kompresijski dio
        "width": image.width,
        "height": image.height,
        "num_pixels": image.num_pixels,
        "compressed_bytes": image.compressed_len,
        "compressed_bpp_serialized": (image.compressed_len * 8.0) / image.num_pixels,
        "psnr_clean": image.psnr_clean,

        # DNA encoding metadata
        "payload_bytes": PAYLOAD_BYTES,
        "num_chunks": metadata.num_chunks,
        "generated_oligos": metadata.generated_oligos,
        "target_oligos": metadata.target_oligos,
        "attempted_seeds": metadata.attempted_seeds,
        "dna_acceptance_rate": acceptance_rate,
        "rejected_gc": metadata.rejected_gc,
        "rejected_homopolymer": metadata.rejected_homopolymer,

        # Simulirane greške
        "input_oligos": error_stats.input_oligos,
        "oligos_after_loss": error_stats.output_oligos,
        "lost_oligos": error_stats.lost_oligos,
        "substitutions": error_stats.substitutions,
        "substituted_oligos": error_stats.substituted_oligos,

        # Teorijsko očekivanje validnih oliga bez greške
        "theoretical_oligo_survival": survival_theory,
        "expected_valid_without_loss": expected_valid_without_loss,
        "expected_valid_with_loss": expected_valid_with_loss,

        # DNA decoding stats
        "valid_oligos": decode_stats.valid_oligos,
        "discarded_checksum": decode_stats.discarded_checksum,
        "discarded_length": decode_stats.discarded_length,
        "discarded_invalid_base": decode_stats.discarded_invalid_base,
        "decoded_chunks": decode_stats.decoded_chunks,
        "decode_iterations": decode_stats.iterations,
        "success_before_hash": decode_stats.success_before_hash,
        "bitstream_hash_ok": decode_stats.hash_ok,

        # End-to-end status
        "dna_decode_success": dna_decode_success,
        "decompress_success": decompress_success,
        "end_to_end_success": end_to_end_success,

        # Kvalitet slike nakon uspješne rekonstrukcije
        "psnr_recovered": psnr_recovered,
        "degradation_db": degradation_db,

        # Vrijeme i poruke
        "trial_time_sec": total_time,
        "error_message": error_message,
    }


# ============================================================
# 10. Agregacija rezultata
# ============================================================

GROUP_COLUMNS = [
    "scenario",
    "redundancy",
    "sub_rate",
    "sub_rate_pct",
    "loss_rate",
    "loss_rate_pct",
]


def add_confidence_intervals(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Dodaje 95% Wilson granice iz successes i n_trials kolona."""
    result = dataframe.copy()
    intervals = [
        wilson_interval(int(successes), int(trials))
        for successes, trials in zip(result["successes"], result["n_trials"])
    ]
    result["success_rate_ci95_low"] = [interval[0] for interval in intervals]
    result["success_rate_ci95_high"] = [interval[1] for interval in intervals]
    return result


def summarize_per_image(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Agregira Monte Carlo ponavljanja zasebno za svaku sliku i uslov."""
    group_columns = ["image", "codec", "quality", *GROUP_COLUMNS]
    per_image = per_run_df.groupby(group_columns, as_index=False).agg(
        n_trials=("end_to_end_success", "count"),
        successes=("end_to_end_success", "sum"),
        success_rate=("end_to_end_success", "mean"),
        psnr_clean=("psnr_clean", "first"),
        psnr_recovered_mean=("psnr_recovered", "mean"),
        compressed_bytes=("compressed_bytes", "first"),
        compressed_bpp_serialized=("compressed_bpp_serialized", "first"),
        num_chunks=("num_chunks", "first"),
        generated_oligos=("generated_oligos", "first"),
        dna_acceptance_rate=("dna_acceptance_rate", "first"),
        valid_oligos_mean=("valid_oligos", "mean"),
        valid_oligos_std=("valid_oligos", "std"),
        discarded_checksum_mean=("discarded_checksum", "mean"),
        decoded_chunks_mean=("decoded_chunks", "mean"),
        substitutions_mean=("substitutions", "mean"),
        lost_oligos_mean=("lost_oligos", "mean"),
        trial_time_sec_mean=("trial_time_sec", "mean"),
    )
    per_image = add_confidence_intervals(per_image)
    numeric_columns = per_image.select_dtypes(include=[np.number]).columns
    per_image[numeric_columns] = per_image[numeric_columns].round(6)
    return per_image.sort_values([*GROUP_COLUMNS, "image"])


def summarize_results(
    per_run_df: pd.DataFrame, per_image_df: pd.DataFrame
) -> pd.DataFrame:
    """Agregira rezultate i izvještava pooled i između-slika statistiku."""
    grouped = per_run_df.groupby(GROUP_COLUMNS, as_index=False)
    summary = grouped.agg(
        n_trials=("end_to_end_success", "count"),
        n_images=("image", "nunique"),
        successes=("end_to_end_success", "sum"),
        success_rate=("end_to_end_success", "mean"),
        psnr_clean_mean=("psnr_clean", "mean"),
        psnr_recovered_mean=("psnr_recovered", "mean"),
        degradation_db_mean=("degradation_db", "mean"),
        compressed_bytes_mean=("compressed_bytes", "mean"),
        compressed_bpp_serialized_mean=("compressed_bpp_serialized", "mean"),
        num_chunks_mean=("num_chunks", "mean"),
        generated_oligos_mean=("generated_oligos", "mean"),
        attempted_seeds_mean=("attempted_seeds", "mean"),
        dna_acceptance_rate_mean=("dna_acceptance_rate", "mean"),
        oligos_after_loss_mean=("oligos_after_loss", "mean"),
        lost_oligos_mean=("lost_oligos", "mean"),
        substitutions_mean=("substitutions", "mean"),
        substituted_oligos_mean=("substituted_oligos", "mean"),
        valid_oligos_mean=("valid_oligos", "mean"),
        discarded_checksum_mean=("discarded_checksum", "mean"),
        decoded_chunks_mean=("decoded_chunks", "mean"),
        theoretical_oligo_survival_mean=("theoretical_oligo_survival", "mean"),
        expected_valid_with_loss_mean=("expected_valid_with_loss", "mean"),
        trial_time_sec_mean=("trial_time_sec", "mean"),
    )
    summary = add_confidence_intervals(summary)

    image_variation = per_image_df.groupby(GROUP_COLUMNS, as_index=False).agg(
        image_success_rate_mean=("success_rate", "mean"),
        image_success_rate_std=("success_rate", "std"),
        image_success_rate_min=("success_rate", "min"),
        image_success_rate_max=("success_rate", "max"),
    )
    summary = summary.merge(
        image_variation, on=GROUP_COLUMNS, how="left", validate="one_to_one"
    )

    numeric_columns = summary.select_dtypes(include=[np.number]).columns
    summary[numeric_columns] = summary[numeric_columns].round(6)
    return summary.sort_values(["scenario", "redundancy", "sub_rate", "loss_rate"])


def create_legacy_error_csv(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pravi kompatibilni CSV za starije plotting skripte.

    Uzima samo:
        scenario = substitution_only
        redundancy = 3.0
        loss_rate = 0.0

    Kolone su slične starom error_simulation.csv, ali sada su metodološki bolje:
        - success_rate je stvarna stopa uspješnosti
        - psnr_err je prosječni PSNR samo za uspješne rekonstrukcije
    """
    legacy = summary_df[
        (summary_df["scenario"] == "substitution_only")
        & (summary_df["redundancy"] == 3.0)
        & (summary_df["loss_rate"] == 0.0)
    ].copy()

    legacy = legacy.rename(columns={
        "psnr_recovered_mean": "psnr_err",
        "degradation_db_mean": "degradacija_db",
    })

    columns = [
        "sub_rate",
        "success_rate",
        "psnr_clean_mean",
        "psnr_err",
        "degradacija_db",
        "valid_oligos_mean",
        "discarded_checksum_mean",
        "decoded_chunks_mean",
        "expected_valid_with_loss_mean",
    ]

    return legacy[columns]


# ============================================================
# 11. Glavni program
# ============================================================

def main(argv: list[str] | None = None) -> None:
    config = parse_args(argv)
    device = torch.device(config.device)
    set_reproducibility(config.global_seed)
    config.results_dir.mkdir(parents=True, exist_ok=True)

    config_path = config.results_dir / "error_simulation_config.json"
    per_run_path = config.results_dir / "error_simulation_per_run.csv"
    current_config = config.to_dict()
    if per_run_path.exists():
        if not config_path.exists():
            raise FileNotFoundError(
                "Pronadjen je checkpoint bez error_simulation_config.json. "
                "Premjestite checkpoint ili koristite novi --results-dir."
            )
        existing_config = json.loads(config_path.read_text(encoding="utf-8"))
        validate_resume_config(existing_config, current_config)
    atomic_write_json(current_config, config_path)

    checkpoint_df = load_checkpoint(per_run_path)
    completed_trial_seeds = {
        int(seed) for seed in checkpoint_df.get("run_seed", pd.Series(dtype="uint64"))
    }
    del checkpoint_df

    print("=" * 70)
    print("DNA error simulation za AI kompresiju i DNA Fountain storage")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Model: {config.model_name}, quality={config.quality}")
    print(f"Redundancies: {list(config.redundancies)}")
    print(f"N_RUNS: {config.n_runs}")
    print(f"Global seed: {config.global_seed}")
    print(f"Kodak folder: {config.kodak_dir}")
    print(f"Results folder: {config.results_dir}")
    print(f"Config: {config_path}")
    print(f"Checkpoint interval: {config.checkpoint_every} trialova")
    print(f"Nastavak: {len(completed_trial_seeds)} trialova vec zavrseno")
    print("=" * 70)

    image_paths = get_kodak_images(config.kodak_dir, config.max_images)

    model = build_model(config.quality, device)

    prepared_images = prepare_images(model, image_paths, config, device)
    prepared_dna_all = prepare_dna_for_images(prepared_images, list(config.redundancies))

    degree_analysis_df = create_degree_analysis(prepared_dna_all)
    degree_analysis_path = config.results_dir / "dna_degree_analysis.csv"
    degree_analysis_df.to_csv(degree_analysis_path, index=False)

    storage_overhead_df = create_storage_overhead_analysis(
        prepared_dna_all, degree_analysis_df
    )
    storage_overhead_path = config.results_dir / "dna_storage_overhead.csv"
    storage_overhead_df.to_csv(storage_overhead_path, index=False)

    # Mapa da brzo pronađemo DNA zapis za datu sliku i redundanciju.
    dna_by_key: dict[tuple[str, float], PreparedDNA] = {
        (item.image.image_name, item.redundancy): item
        for item in prepared_dna_all
    }

    scenario_combinations = build_scenarios(config)

    total_trials = (
        len(image_paths)
        * len(scenario_combinations)
        * config.n_runs
    )

    print("\n" + "=" * 70)
    print("Pokretanje Monte Carlo simulacije DNA grešaka")
    print("=" * 70)
    print(f"Ukupan broj trialova: {total_trials}")
    print("=" * 70)

    pending_rows: list[dict[str, Any]] = []
    used_trial_seeds: set[int] = set(completed_trial_seeds)
    trial_counter = len(completed_trial_seeds)

    if trial_counter > total_trials:
        raise ValueError(
            "Checkpoint ima vise trialova nego trenutna konfiguracija eksperimenta."
        )

    for scenario_name, redundancy, sub_rate, loss_rate in scenario_combinations:
        print(
            f"\nScenario={scenario_name} | "
            f"redundancy={redundancy:.1f}x | "
            f"sub_rate={sub_rate:.4f} | "
            f"loss_rate={loss_rate:.2f}"
        )

        scenario_successes = 0
        scenario_trials = 0

        for img_path in image_paths:
            prepared_dna = dna_by_key[(img_path.name, redundancy)]

            for run_index in range(config.n_runs):
                run_seed = derive_trial_seed(
                    global_seed=config.global_seed,
                    image_name=img_path.name,
                    scenario_name=scenario_name,
                    redundancy=redundancy,
                    sub_rate=sub_rate,
                    loss_rate=loss_rate,
                    run_index=run_index,
                )
                if run_seed in completed_trial_seeds:
                    continue
                if run_seed in used_trial_seeds:
                    raise RuntimeError(
                        "Detektovana je kolizija izvedenih trial seed vrijednosti."
                    )
                used_trial_seeds.add(run_seed)
                trial_counter += 1
                scenario_trials += 1

                row = run_single_trial(
                    model=model,
                    prepared_dna=prepared_dna,
                    scenario_name=scenario_name,
                    sub_rate=sub_rate,
                    loss_rate=loss_rate,
                    run_index=run_index,
                    run_seed=run_seed,
                    device=device,
                )

                pending_rows.append(row)

                if row["end_to_end_success"]:
                    scenario_successes += 1

                if trial_counter % 50 == 0:
                    print(
                        f"  Progress {trial_counter}/{total_trials} | "
                        f"last success={row['end_to_end_success']} | "
                        f"valid={row['valid_oligos']} | "
                        f"decoded={row['decoded_chunks']}/{row['num_chunks']}"
                    )

                if len(pending_rows) >= config.checkpoint_every:
                    saved_count = append_checkpoint(pending_rows, per_run_path)
                    pending_rows.clear()
                    print(f"  Checkpoint sacuvan: {saved_count}/{total_trials}")

        if scenario_trials:
            print(
                f"  Novi trialovi - success rate: "
                f"{scenario_successes}/{scenario_trials} = "
                f"{scenario_successes / scenario_trials:.3f}"
            )
        else:
            print("  Scenario je vec kompletiran u checkpointu.")

    if pending_rows:
        saved_count = append_checkpoint(pending_rows, per_run_path)
        pending_rows.clear()
        print(f"  Checkpoint sacuvan: {saved_count}/{total_trials}")

    per_run_df = load_checkpoint(per_run_path)
    if len(per_run_df) != total_trials:
        raise RuntimeError(
            f"Checkpoint ima {len(per_run_df)} redova, a ocekivano je {total_trials}."
        )

    per_image_df = summarize_per_image(per_run_df)
    per_image_path = config.results_dir / "error_simulation_per_image.csv"
    per_image_df.to_csv(per_image_path, index=False)

    summary_df = summarize_results(per_run_df, per_image_df)

    summary_path = config.results_dir / "error_simulation_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    legacy_df = create_legacy_error_csv(summary_df)

    legacy_path = config.results_dir / "error_simulation.csv"
    legacy_df.to_csv(legacy_path, index=False)

    print("\n" + "=" * 70)
    print("Gotovo.")
    print(f"Detaljni rezultati: {per_run_path}")
    print(f"Rezultati po slikama: {per_image_path}")
    print(f"Agregirani rezultati: {summary_path}")
    print(f"Storage overhead: {storage_overhead_path}")
    print(f"Analiza stepena: {degree_analysis_path}")
    print(f"Kompatibilni CSV: {legacy_path}")
    print("=" * 70)

    print("\nSažetak substitution_only, redundancy=3.0:")
    print(legacy_df.to_string(index=False))


if __name__ == "__main__":
    main()

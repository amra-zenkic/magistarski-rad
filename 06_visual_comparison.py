from __future__ import annotations

import math
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from compressai.zoo import mbt2018
from PIL import Image
from torchvision import transforms

from dna_codec import decode_from_dna, encode_to_dna
from compressai_bitstream import (
    deserialize_compressai_bitstream,
    serialize_compressai_bitstream,
)


IMAGE_PATH = Path("kodak/kodim07.png")
OUTPUT_PATH = Path("results/figures/visual_comparison.png")
QUALITY = 3
REDUNDANCY = 3.0
SUBSTITUTION_RATE = 0.003
CHANNEL_SEED = 42
MODEL_NAME = "minnen2018"


def introduce_substitutions(
    oligos: list[str], sub_rate: float, seed: int
) -> tuple[list[str], int]:
    """Apply the same independent, uniform substitution model as experiment 04."""
    rng = random.Random(seed)
    nucleotides = ("A", "T", "C", "G")
    mutated: list[str] = []
    substitution_count = 0
    for oligo in oligos:
        bases: list[str] = []
        for base in oligo:
            if rng.random() < sub_rate:
                bases.append(rng.choice([item for item in nucleotides if item != base]))
                substitution_count += 1
            else:
                bases.append(base)
        mutated.append("".join(bases))
    return mutated, substitution_count


def calc_psnr(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    mse = torch.mean((original - reconstructed) ** 2).item()
    return 100.0 if mse == 0 else -10.0 * math.log10(mse)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    return (
        tensor.detach().cpu().squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = mbt2018(quality=QUALITY, pretrained=True).to(device).eval()
    try:
        model.update(force=True)
    except TypeError:
        model.update()

    image = Image.open(IMAGE_PATH).convert("RGB")
    original = transforms.ToTensor()(image).unsqueeze(0).to(device)
    width, height = image.size

    # Use the real entropy-coded reconstruction for the clean comparison.
    with torch.no_grad():
        compressed = model.compress(original)
        clean = model.decompress(
            compressed["strings"], compressed["shape"]
        )["x_hat"].clamp(0, 1)

    serialized = serialize_compressai_bitstream(
        compressed, codec_name=MODEL_NAME, quality=QUALITY
    )
    serialized_bpp = len(serialized) * 8.0 / (width * height)
    clean_psnr = calc_psnr(original, clean)

    oligos, metadata = encode_to_dna(
        serialized, redundancy=REDUNDANCY, verbose=False
    )
    errored_oligos, substitution_count = introduce_substitutions(
        oligos, sub_rate=SUBSTITUTION_RATE, seed=CHANNEL_SEED
    )
    decode_result = decode_from_dna(errored_oligos, metadata, verbose=False)

    recovered = None
    recovered_psnr = None
    if decode_result.success and decode_result.data is not None:
        recovered_compressed = deserialize_compressai_bitstream(decode_result.data)
        with torch.no_grad():
            recovered = model.decompress(
                recovered_compressed["strings"], recovered_compressed["shape"]
            )["x_hat"].clamp(0, 1)
        recovered_psnr = calc_psnr(original, recovered)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"Vizualna usporedba — {IMAGE_PATH.name} (Minnen2018, quality={QUALITY})",
        fontsize=13, fontweight="bold",
    )

    axes[0].imshow(tensor_to_image(original))
    axes[0].set_title(f"Original\n({width}×{height})", fontsize=11)

    axes[1].imshow(tensor_to_image(clean))
    axes[1].set_title(
        f"AI kompresija\nBPP={serialized_bpp:.3f}, PSNR={clean_psnr:.2f} dB",
        fontsize=11,
    )

    if recovered is not None and recovered_psnr is not None:
        axes[2].imshow(tensor_to_image(recovered))
        axes[2].set_title(
            f"AI + DNA, supstitucije={SUBSTITUTION_RATE * 100:.1f}%\n"
            f"uspješna rekonstrukcija, PSNR={recovered_psnr:.2f} dB",
            fontsize=11,
        )
    else:
        axes[2].imshow(np.full((height, width, 3), 0.92))
        axes[2].text(
            0.5, 0.5, "Nema rekonstruisane slike",
            transform=axes[2].transAxes, ha="center", va="center",
            fontsize=13, color="#9B1C1C",
        )
        axes[2].set_title(
            f"AI + DNA, supstitucije={SUBSTITUTION_RATE * 100:.1f}%\n"
            f"neuspjeh ({decode_result.stats.decoded_chunks}/{metadata.num_chunks} chunkova)",
            fontsize=11,
        )

    for axis in axes:
        axis.axis("off")

    fig.text(
        0.5, 0.015,
        f"Oligi: {len(oligos)} | supstituisane baze: {substitution_count} | "
        f"CRC-validni oligi: {decode_result.stats.valid_oligos}",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Slika snimljena: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

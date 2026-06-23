"""
02_evaluate_compression.py

Evaluacija kompresijskih metoda na Kodak datasetu.

Ovaj fajl radi tri stvari:

1. Evaluira klasični JPEG baseline.
2. Evaluira naučene AI modele kompresije:
   - Scale Hyperprior, Ballé et al. 2018
   - Minnen2018, Joint Autoregressive + Hierarchical Priors
3. Računa metrike:
   - PSNR
   - MS-SSIM
   - estimated BPP za AI modele
   - actual BPP iz stvarnih entropy-coded bitstreamova

Važna metodološka napomena:
Kod naučenih modela razlikujemo:

- bpp_estimated:
  Procijenjeni bitrate iz likelihood vrijednosti dobijenih forward prolazom.
  Ovo se često koristi u learned compression literaturi.

- bpp_actual:
  Stvarni bitrate iz CompressAI entropy-coded streamova dobijenih pomoću model.compress().
  Ovo je važnije za DNA storage, jer stvarni broj bitova određuje koliko podataka
  ulazi u DNA Fountain kodiranje.

Glavni izlazi:
- results/compression_per_image.csv
  Rezultati za svaku pojedinačnu sliku.

- results/baseline_results.csv
  Agregirani rezultati po modelu i quality nivou.
  Ovaj fajl je kompatibilan sa kasnijim skriptama za crtanje grafova.

- results/compression_summary_detailed.csv
  Detaljniji agregirani rezultati sa standardnim devijacijama.
"""

from __future__ import annotations

import io
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from pytorch_msssim import ms_ssim

# VAŽNO:
# bmshj2018_hyperprior je pravi Scale Hyperprior model.
# bmshj2018_factorized NIJE Scale Hyperprior, nego Factorized Prior.
from compressai.zoo import bmshj2018_hyperprior, mbt2018


# ============================================================
# 1. Globalne postavke eksperimenta
# ============================================================

KODAK_DIR = Path("kodak")
RESULTS_DIR = Path("results")

# Quality nivoi za naučene CompressAI modele.
# CompressAI modeli obično imaju quality nivoe 1-8.
# Ovdje zadržavamo 1-6 jer daje BPP opseg sličan JPEG baselineu.
QUALITY_LEVELS = [1, 2, 3, 4, 5, 6]

# JPEG quality nivoi. JPEG koristi skalu 1-95/100, ne 1-8.
JPEG_QUALITIES = [10, 20, 30, 50, 70, 90]

# JPEG podešavanja:
# optimize=True daje jači JPEG baseline jer smanjuje veličinu fajla
# bez promjene vizuelnog kvaliteta.
#
# subsampling=0 znači 4:4:4, tj. bez hromatskog poduzorkovanja.
# To je metodološki čistije kada PSNR i MS-SSIM računamo na RGB kanalima.
JPEG_OPTIMIZE = True
JPEG_SUBSAMPLING = 0

# Device:
# Za potpunu reproduktivnost može se ručno postaviti:
#   EVAL_DEVICE=cpu python 02_evaluate_compression.py
#
# Automatski koristimo CUDA ako postoji, inače CPU.
DEVICE = torch.device(os.environ.get(
    "EVAL_DEVICE",
    "cuda" if torch.cuda.is_available() else "cpu"
))

RANDOM_SEED = 1234


# ============================================================
# 2. Konfiguracija AI modela
# ============================================================

@dataclass(frozen=True)
class LearnedCodecConfig:
    """
    Jedna konfiguracija naučenog modela kompresije.

    key:
        Kratki naziv koji ide u CSV fajlove.

    display_name:
        Akademski naziv koji se može koristiti u tabelama i grafovima.

    factory:
        CompressAI funkcija koja kreira model.

    quality_levels:
        Lista quality nivoa koji se evaluiraju.
    """
    key: str
    display_name: str
    factory: Callable[..., torch.nn.Module]
    quality_levels: list[int]


LEARNED_CODECS = [
    LearnedCodecConfig(
        key="scale_hyperprior",
        display_name="Scale Hyperprior (Ballé et al. 2018)",
        factory=bmshj2018_hyperprior,
        quality_levels=QUALITY_LEVELS,
    ),
    LearnedCodecConfig(
        key="minnen2018",
        display_name="Minnen2018 (Joint Autoregressive + Hyperprior)",
        factory=mbt2018,
        quality_levels=QUALITY_LEVELS,
    ),
]


# ============================================================
# 3. Reproducibilnost
# ============================================================

def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    """
    Postavlja seed vrijednosti radi lakše reprodukcije eksperimenata.

    Kompresijski modeli u eval modu su deterministički, ali je dobra praksa
    dokumentovati i kontrolisati slučajne generatore.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ============================================================
# 4. Pomoćne funkcije za slike i metrike
# ============================================================

TO_TENSOR = transforms.ToTensor()


def load_image_tensor(img_path: Path) -> tuple[Image.Image, torch.Tensor]:
    """
    Učitava sliku kao RGB i vraća:
    - PIL sliku
    - PyTorch tenzor oblika [1, 3, H, W] u opsegu [0, 1]
    """
    img = Image.open(img_path).convert("RGB")
    x = TO_TENSOR(img).unsqueeze(0).to(DEVICE)
    return img, x


def calc_psnr(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    """
    Računa PSNR između originalne i rekonstruisane slike.

    Pošto su tenzori u opsegu [0, 1], maksimalna vrijednost piksela je 1.
    Formula je tada:

        PSNR = -10 * log10(MSE)

    Veći PSNR znači manju pikselnu grešku.
    """
    mse = torch.mean((original - reconstructed) ** 2).item()

    if mse == 0:
        return 100.0

    return -10.0 * math.log10(mse)


def calc_msssim(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    """
    Računa MS-SSIM između originalne i rekonstruisane slike.

    MS-SSIM je perceptualna metrika.
    Vrijednost bliža 1 znači veću sličnost.
    """
    return ms_ssim(original, reconstructed, data_range=1.0).item()


def calc_estimated_bpp_from_likelihoods(
    output: dict[str, Any],
    num_pixels: int
) -> float:
    """
    Računa estimated BPP za naučene modele pomoću likelihood vrijednosti.

    Ovo je procjena broja bitova:

        estimated_bits = sum(-log2(likelihoods))

    Ova vrijednost se često koristi u learned image compression literaturi,
    ali za DNA storage nije dovoljna sama po sebi jer ne predstavlja nužno
    stvarni broj bajtova koji će biti pohranjen.
    """
    if "likelihoods" not in output:
        return float("nan")

    total_bits = 0.0

    for likelihood in output["likelihoods"].values():
        # Dodajemo malu vrijednost da izbjegnemo log2(0).
        likelihood = torch.clamp(likelihood, min=1e-9)
        total_bits += torch.sum(-torch.log2(likelihood)).item()

    return total_bits / num_pixels


def count_bytes_recursive(obj: Any) -> int:
    """
    Rekurzivno broji bajtove unutar CompressAI compressed["strings"] objekta.

    CompressAI obično vraća nested strukturu oblika:
        compressed["strings"] = [[y_string], [z_string]]

    gdje su y_string i z_string bajtovski entropy-coded streamovi.

    Za DNA storage je ova vrijednost važna jer predstavlja stvarni broj bajtova
    komprimiranog zapisa, bez Python pickle overheada.
    """
    if obj is None:
        return 0

    if isinstance(obj, (bytes, bytearray)):
        return len(obj)

    if isinstance(obj, (list, tuple)):
        return sum(count_bytes_recursive(item) for item in obj)

    if isinstance(obj, dict):
        return sum(count_bytes_recursive(value) for value in obj.values())

    return 0


def count_streams_recursive(obj: Any) -> int:
    """
    Broji koliko pojedinačnih byte streamova postoji u nested strukturi.
    Ovo je korisno za dokumentovanje CompressAI izlaza.
    """
    if isinstance(obj, (bytes, bytearray)):
        return 1

    if isinstance(obj, (list, tuple)):
        return sum(count_streams_recursive(item) for item in obj)

    if isinstance(obj, dict):
        return sum(count_streams_recursive(value) for value in obj.values())

    return 0


# ============================================================
# 5. Pomoćne funkcije za modele
# ============================================================

def build_learned_model(
    config: LearnedCodecConfig,
    quality: int
) -> torch.nn.Module:
    """
    Kreira pretrained CompressAI model za dati quality nivo.

    net.update() je važan prije model.compress(), jer CompressAI mora imati
    pripremljene CDF tabele za entropy coding.
    """
    model = config.factory(quality=quality, pretrained=True)
    model = model.to(DEVICE).eval()

    # Različite verzije CompressAI mogu imati različit potpis update funkcije.
    try:
        model.update(force=True)
    except TypeError:
        model.update()

    return model


# ============================================================
# 6. Evaluacija naučenih AI modela
# ============================================================

def evaluate_learned_codec(
    config: LearnedCodecConfig,
    image_paths: list[Path]
) -> list[dict[str, Any]]:
    """
    Evaluira jedan naučeni model za sve quality nivoe i sve Kodak slike.

    Za svaki model i sliku računamo:

    - PSNR i MS-SSIM iz stvarne rekonstrukcije nakon model.compress()
      i model.decompress()

    - bpp_estimated iz likelihood vrijednosti

    - bpp_actual iz stvarnog entropy-coded byte streama

    Time dobijamo i standardnu learned-compression metriku i metriku relevantnu
    za DNA storage.
    """
    rows: list[dict[str, Any]] = []

    print("\n" + "=" * 70)
    print(config.display_name)
    print("=" * 70)

    for quality in config.quality_levels:
        print(f"\nQuality {quality}")

        model = build_learned_model(config, quality)

        psnr_values = []
        msssim_values = []
        bpp_estimated_values = []
        bpp_actual_values = []

        for img_path in image_paths:
            img, x = load_image_tensor(img_path)
            width, height = img.size
            num_pixels = width * height

            with torch.no_grad():
                # Forward prolaz koristimo za estimated BPP.
                forward_start = time.perf_counter()
                out_forward = model(x)
                forward_time = time.perf_counter() - forward_start

                bpp_estimated = calc_estimated_bpp_from_likelihoods(
                    out_forward,
                    num_pixels
                )

                # Stvarna kompresija u entropy-coded byte streamove.
                encode_start = time.perf_counter()
                compressed = model.compress(x)
                encode_time = time.perf_counter() - encode_start

                stream_bytes = count_bytes_recursive(compressed["strings"])
                num_streams = count_streams_recursive(compressed["strings"])
                bpp_actual = (stream_bytes * 8.0) / num_pixels

                # Stvarna dekompresija iz byte streamova.
                decode_start = time.perf_counter()
                decompressed = model.decompress(
                    compressed["strings"],
                    compressed["shape"]
                )
                decode_time = time.perf_counter() - decode_start

                x_hat = decompressed["x_hat"].clamp(0, 1)

            psnr = calc_psnr(x, x_hat)
            mssim = calc_msssim(x, x_hat)

            psnr_values.append(psnr)
            msssim_values.append(mssim)
            bpp_estimated_values.append(bpp_estimated)
            bpp_actual_values.append(bpp_actual)

            rows.append({
                "koder": config.key,
                "display_name": config.display_name,
                "codec_type": "learned",
                "image": img_path.name,
                "quality": quality,
                "width": width,
                "height": height,
                "num_pixels": num_pixels,

                # Kvalitet rekonstrukcije
                "psnr_db": round(psnr, 6),
                "ms_ssim": round(mssim, 6),

                # Dvije vrste BPP-a
                "bpp_estimated": round(bpp_estimated, 6),
                "bpp_actual": round(bpp_actual, 6),

                # bpp je alias koji koristimo za glavne grafove.
                # Za DNA storage je relevantniji actual BPP.
                "bpp": round(bpp_actual, 6),

                # Veličina stvarnog CompressAI streama
                "compressed_bytes": stream_bytes,
                "num_streams": num_streams,
                "compressed_shape": str(compressed["shape"]),

                # Vrijeme izvršavanja
                "forward_time_sec": round(forward_time, 6),
                "encode_time_sec": round(encode_time, 6),
                "decode_time_sec": round(decode_time, 6),

                # JPEG parametri nisu primjenjivi
                "jpeg_optimize": None,
                "jpeg_subsampling": None,
            })

        print(
            f"  AVG PSNR={np.mean(psnr_values):.2f} dB | "
            f"AVG MS-SSIM={np.mean(msssim_values):.4f} | "
            f"AVG BPP actual={np.mean(bpp_actual_values):.4f} | "
            f"AVG BPP estimated={np.mean(bpp_estimated_values):.4f}"
        )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return rows


# ============================================================
# 7. Evaluacija JPEG baseline-a
# ============================================================

def evaluate_jpeg(
    image_paths: list[Path],
    quality_levels: list[int]
) -> list[dict[str, Any]]:
    """
    Evaluira JPEG baseline.

    Za JPEG je BPP jednostavno:

        bpp = veličina JPEG fajla u bitima / broj piksela

    Za JPEG nema estimated BPP iz likelihooda, pa se bpp_estimated postavlja
    na NaN.
    """
    rows: list[dict[str, Any]] = []

    print("\n" + "=" * 70)
    print("JPEG baseline")
    print("=" * 70)

    for quality in quality_levels:
        print(f"\nJPEG quality {quality}")

        psnr_values = []
        msssim_values = []
        bpp_values = []

        for img_path in image_paths:
            img, x = load_image_tensor(img_path)
            width, height = img.size
            num_pixels = width * height

            # Kompresija u memorijski buffer.
            buffer = io.BytesIO()

            save_kwargs = {
                "format": "JPEG",
                "quality": quality,
                "optimize": JPEG_OPTIMIZE,
                "subsampling": JPEG_SUBSAMPLING,
            }

            encode_start = time.perf_counter()
            img.save(buffer, **save_kwargs)
            encode_time = time.perf_counter() - encode_start

            compressed_bytes = buffer.tell()
            bpp_actual = (compressed_bytes * 8.0) / num_pixels

            # Rekonstrukcija JPEG slike iz memorije.
            buffer.seek(0)

            decode_start = time.perf_counter()
            img_rec = Image.open(buffer).convert("RGB")
            x_hat = TO_TENSOR(img_rec).unsqueeze(0).to(DEVICE)
            decode_time = time.perf_counter() - decode_start

            psnr = calc_psnr(x, x_hat)
            mssim = calc_msssim(x, x_hat)

            psnr_values.append(psnr)
            msssim_values.append(mssim)
            bpp_values.append(bpp_actual)

            rows.append({
                "koder": "jpeg",
                "display_name": "JPEG baseline",
                "codec_type": "classical",
                "image": img_path.name,
                "quality": quality,
                "width": width,
                "height": height,
                "num_pixels": num_pixels,

                # Kvalitet rekonstrukcije
                "psnr_db": round(psnr, 6),
                "ms_ssim": round(mssim, 6),

                # Za JPEG je actual BPP direktno veličina JPEG fajla.
                "bpp_estimated": np.nan,
                "bpp_actual": round(bpp_actual, 6),
                "bpp": round(bpp_actual, 6),

                # JPEG ima jedan komprimirani fajl/stream.
                "compressed_bytes": compressed_bytes,
                "num_streams": 1,
                "compressed_shape": None,

                # Vrijeme izvršavanja
                "forward_time_sec": None,
                "encode_time_sec": round(encode_time, 6),
                "decode_time_sec": round(decode_time, 6),

                # JPEG parametri radi reproducibilnosti
                "jpeg_optimize": JPEG_OPTIMIZE,
                "jpeg_subsampling": JPEG_SUBSAMPLING,
            })

        print(
            f"  AVG PSNR={np.mean(psnr_values):.2f} dB | "
            f"AVG MS-SSIM={np.mean(msssim_values):.4f} | "
            f"AVG BPP={np.mean(bpp_values):.4f}"
        )

    return rows


# ============================================================
# 8. Agregacija rezultata
# ============================================================

def summarize_results(per_image_df: pd.DataFrame) -> pd.DataFrame:
    """
    Agregira rezultate po modelu i quality nivou.

    Glavni CSV baseline_results.csv zadržava kolone:
        koder, quality, psnr, bpp, ms_ssim

    To omogućava da postojeći plotting kod i dalje radi.

    Dodatno čuvamo:
        - standardne devijacije
        - actual BPP
        - estimated BPP
        - prosječnu veličinu bitstreama
        - vrijeme kodiranja/dekodiranja
    """
    grouped = per_image_df.groupby(
        ["koder", "display_name", "codec_type", "quality"],
        as_index=False
    )

    summary = grouped.agg(
        n_images=("image", "nunique"),

        psnr=("psnr_db", "mean"),
        psnr_std=("psnr_db", "std"),

        ms_ssim=("ms_ssim", "mean"),
        ms_ssim_std=("ms_ssim", "std"),

        bpp=("bpp", "mean"),
        bpp_std=("bpp", "std"),

        bpp_actual=("bpp_actual", "mean"),
        bpp_actual_std=("bpp_actual", "std"),

        bpp_estimated=("bpp_estimated", "mean"),
        bpp_estimated_std=("bpp_estimated", "std"),

        compressed_bytes_mean=("compressed_bytes", "mean"),
        compressed_bytes_std=("compressed_bytes", "std"),

        encode_time_sec_mean=("encode_time_sec", "mean"),
        decode_time_sec_mean=("decode_time_sec", "mean"),
    )

    # Za uredniji CSV zaokružujemo numeričke kolone.
    numeric_cols = summary.select_dtypes(include=[np.number]).columns
    summary[numeric_cols] = summary[numeric_cols].round(6)

    # Sortiranje za preglednost.
    codec_order = {
        "scale_hyperprior": 0,
        "minnen2018": 1,
        "jpeg": 2,
    }

    summary["codec_order"] = summary["koder"].map(codec_order)
    summary = summary.sort_values(["codec_order", "quality"])
    summary = summary.drop(columns=["codec_order"])

    return summary


# ============================================================
# 9. Učitavanje liste slika
# ============================================================

def get_kodak_images(kodak_dir: Path) -> list[Path]:
    """
    Vraća sortiranu listu Kodak PNG slika.
    Očekuje se 24 slike: kodim01.png ... kodim24.png.
    """
    if not kodak_dir.exists():
        raise FileNotFoundError(
            f"Folder '{kodak_dir}' ne postoji. "
            "Prvo pokreni 01_download_kodak.py."
        )

    image_paths = sorted(kodak_dir.glob("*.png"))

    if len(image_paths) == 0:
        raise FileNotFoundError(
            f"Nema PNG slika u folderu '{kodak_dir}'. "
            "Provjeri da li je dataset preuzet."
        )

    print(f"Pronađeno slika: {len(image_paths)}")

    if len(image_paths) != 24:
        print(
            "UPOZORENJE: Kodak dataset standardno ima 24 slike. "
            f"Trenutno je pronađeno {len(image_paths)} slika."
        )

    return image_paths


# ============================================================
# 10. Glavni program
# ============================================================

def main() -> None:
    set_reproducibility()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Evaluacija kompresije slika za DNA storage")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Kodak folder: {KODAK_DIR}")
    print(f"Results folder: {RESULTS_DIR}")
    print(f"Random seed: {RANDOM_SEED}")
    print("=" * 70)

    image_paths = get_kodak_images(KODAK_DIR)

    all_rows: list[dict[str, Any]] = []

    # 1. Naučeni AI modeli
    for codec_config in LEARNED_CODECS:
        all_rows.extend(evaluate_learned_codec(codec_config, image_paths))

    # 2. JPEG baseline
    all_rows.extend(evaluate_jpeg(image_paths, JPEG_QUALITIES))

    # 3. Rezultati po svakoj pojedinačnoj slici
    per_image_df = pd.DataFrame(all_rows)
    per_image_path = RESULTS_DIR / "compression_per_image.csv"
    per_image_df.to_csv(per_image_path, index=False)

    # 4. Agregirani rezultati
    summary_df = summarize_results(per_image_df)

    # Kompatibilni naziv sa starijim plotting skriptama.
    baseline_path = RESULTS_DIR / "baseline_results.csv"
    summary_df.to_csv(baseline_path, index=False)

    # Dodatni detaljni naziv.
    detailed_path = RESULTS_DIR / "compression_summary_detailed.csv"
    summary_df.to_csv(detailed_path, index=False)

    print("\n" + "=" * 70)
    print("Gotovo.")
    print(f"Rezultati po slikama: {per_image_path}")
    print(f"Agregirani rezultati: {baseline_path}")
    print(f"Detaljni sažetak: {detailed_path}")
    print("=" * 70)

    # Prikaz najvažnijih kolona u konzoli.
    display_cols = [
        "koder",
        "quality",
        "n_images",
        "psnr",
        "bpp",
        "bpp_actual",
        "bpp_estimated",
        "ms_ssim",
        "compressed_bytes_mean",
    ]

    print(summary_df[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()

"""
Na Kodak skupu slika evaluirane su tri metode kompresije: 
JPEG kao klasični baseline, Scale Hyperprior i Minnen2018 
kao predstavnici naučene kompresije slika. Za sve metode 
izračunati su PSNR, MS-SSIM i stvarni BPP. Kod naučenih 
modela dodatno je izračunat estimated BPP na osnovu likelihood 
vrijednosti, dok je za potrebe DNA pohrane kao relevantna veličina 
korišten actual BPP dobijen iz stvarnih entropy-coded streamova.

Rezultati pokazuju da oba naučena modela ostvaruju bolji rate-distortion 
odnos od JPEG-a. Najbolje performanse ostvaruje Minnen2018, koji pri quality nivou 
3 postiže prosječni PSNR od 31.36 dB uz BPP od 0.2877, dok JPEG pri sličnom PSNR području 
zahtijeva znatno veći broj bitova. Interpolacijom rate-distortion krive pokazuje se da Minnen2018 
u PSNR području od 30 do 35 dB zahtijeva približno 2.4× do 2.8× manje bitova od JPEG-a.

Ovi rezultati su posebno značajni u kontekstu DNA pohrane podataka, jer manji BPP 
direktno smanjuje veličinu komprimiranog bitstreama, broj izvornih blokova za Fountain 
kodiranje i broj potrebnih DNA oligo-sekvenci.
"""
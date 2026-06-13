import random, sys, os, math
import pandas as pd
sys.path.insert(0, '.')
from dna_codec import encode_to_dna, decode_from_dna, PAYLOAD_BITS
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import torch
from compressai.zoo import mbt2018

NUCLEOTIDES = list('ATCG')

def introduce_errors(oligos, sub_rate=0.0, seed=42):
    rng = random.Random(seed)
    result = []
    for oligo in oligos:
        new = []
        for base in oligo:
            if rng.random() < sub_rate:
                new.append(rng.choice([b for b in NUCLEOTIDES if b != base]))
            else:
                new.append(base)
        result.append(''.join(new))
    return result

def oligo_loss(oligos, loss_rate=0.0, seed=99):
    rng = random.Random(seed)
    return [o for o in oligos if rng.random() > loss_rate]

def calc_psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 100.0 if mse == 0 else -10 * math.log10(mse)

def full_pipeline(img_path, quality, sub_rate, oligo_loss_rate=0.0):
    import pickle
    model = mbt2018(quality=quality, pretrained=True).eval()
    img = Image.open(img_path).convert("RGB")
    x = transforms.ToTensor()(img).unsqueeze(0)

    with torch.no_grad():
        out = model(x)
    psnr_clean = calc_psnr(x, out["x_hat"].clamp(0, 1))

    with torch.no_grad():
        compressed = model.compress(x)
    compressed_bytes = pickle.dumps(compressed)
    original_len = len(compressed_bytes)

    #oligos, num_chunks = encode_to_dna(compressed_bytes, redundancy=2.0)
    oligos, num_chunks = encode_to_dna(compressed_bytes, redundancy=3.0)

    # Greške u DNA
    oligos_err = introduce_errors(oligos, sub_rate=sub_rate, seed=42)
    oligos_err = oligo_loss(oligos_err, loss_rate=oligo_loss_rate)

    # Dekodiranje — checksum automatski odbacuje koruptirane oligo-e
    recovered_bytes = decode_from_dna(oligos_err, num_chunks)

    try:
        recovered_data = pickle.loads(recovered_bytes[:original_len])
        with torch.no_grad():
            x_hat_err = model.decompress(
                recovered_data['strings'],
                recovered_data['shape']
            )['x_hat'].clamp(0, 1)
        psnr_err = calc_psnr(x, x_hat_err)
    except Exception as e:
        print(f"    Fail ({sub_rate:.3f}): {e}")
        psnr_err = 0.0

    return psnr_clean, psnr_err

if __name__ == "__main__":
    images = sorted([
        os.path.join("kodak", f)
        for f in os.listdir("kodak") if f.endswith(".png")
    ])[:5]

    #SUBSTITUTION_RATES = [0.0, 0.001, 0.005, 0.01, 0.02]
    SUBSTITUTION_RATES = [0.0, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.008, 0.01, 0.02]
    QUALITY = 3

    results = []
    print(f"{'Rate':>6}  {'PSNR_clean':>10}  {'PSNR_err':>10}  {'Degradacija':>12}")
    print("-" * 45)

    for sub_rate in SUBSTITUTION_RATES:
        psnr_clean_list, psnr_err_list = [], []
        for img_path in images:
            clean, err = full_pipeline(img_path, QUALITY, sub_rate)
            psnr_clean_list.append(clean)
            psnr_err_list.append(err)

        avg_clean = np.nanmean(psnr_clean_list)
        avg_err = np.nanmean(psnr_err_list)
        degradacija = avg_clean - avg_err
        print(f"{sub_rate:>6.3f}  {avg_clean:>10.2f}  {avg_err:>10.2f}  {degradacija:>10.2f} dB")

        results.append({
            "sub_rate": sub_rate,
            "psnr_clean": round(avg_clean, 4),
            "psnr_err":   round(avg_err, 4),
            "degradacija_db": round(degradacija, 4)
        })

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(results).to_csv("results/error_simulation.csv", index=False)
    print("\nRezultati snimljeni: results/error_simulation.csv")
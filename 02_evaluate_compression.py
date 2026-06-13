import torch
import math
import os
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms
from compressai.zoo import bmshj2018_factorized, mbt2018
from pytorch_msssim import ms_ssim

# ── Postavke ──────────────────────────────────────────────
KODAK_DIR = "kodak"
QUALITY_LEVELS = [1, 2, 3, 4, 5, 6]
os.makedirs("results", exist_ok=True)

# ── Helper funkcije ────────────────────────────────────────
def calc_psnr(original, reconstructed):
    mse = ((original - reconstructed) ** 2).mean().item()
    if mse == 0:
        return 100.0
    return -10 * math.log10(mse)

def calc_bpp(out, num_pixels):
    num_bits = sum(
        (-torch.log2(lkl).sum().item())
        for lkl in out["likelihoods"].values()
    )
    return num_bits / num_pixels

def calc_msssim(original, reconstructed):
    return ms_ssim(original, reconstructed, data_range=1.0).item()

def evaluate_model(model_name, model, images, quality_levels):
    results = []
    
    for quality in quality_levels:
        print(f"\n  Quality {quality}...")
        
        # Ucitaj model za ovaj quality level
        if model_name == "scale_hyperprior":
            net = bmshj2018_factorized(quality=quality, pretrained=True).eval()
        elif model_name == "minnen2018":
            net = mbt2018(quality=quality, pretrained=True).eval()
        
        psnr_list, msssim_list, bpp_list = [], [], []
        
        for img_path in images:
            img = Image.open(img_path).convert("RGB")
            x = transforms.ToTensor()(img).unsqueeze(0)
            _, _, H, W = x.shape
            num_pixels = H * W
            
            with torch.no_grad():
                out = net(x)
            
            x_hat = out["x_hat"].clamp(0, 1)
            
            psnr = calc_psnr(x, x_hat)
            bpp  = calc_bpp(out, num_pixels)
            mssm = calc_msssim(x, x_hat)
            
            psnr_list.append(psnr)
            bpp_list.append(bpp)
            msssim_list.append(mssm)
        
        avg_psnr   = sum(psnr_list) / len(psnr_list)
        avg_bpp    = sum(bpp_list) / len(bpp_list)
        avg_msssim = sum(msssim_list) / len(msssim_list)
        
        print(f"    PSNR={avg_psnr:.2f} dB  BPP={avg_bpp:.4f}  MS-SSIM={avg_msssim:.4f}")
        
        results.append({
            "koder": model_name,
            "quality": quality,
            "psnr": round(avg_psnr, 4),
            "bpp": round(avg_bpp, 4),
            "ms_ssim": round(avg_msssim, 4)
        })
    
    return results

def evaluate_jpeg(images, quality_levels_jpeg):
    """JPEG koristi quality 10-95, ne 1-8 kao naučeni koderi"""
    import io
    results = []
    
    for quality in quality_levels_jpeg:
        print(f"\n  JPEG quality {quality}...")
        psnr_list, msssim_list, bpp_list = [], [], []
        
        for img_path in images:
            img = Image.open(img_path).convert("RGB")
            W, H = img.size
            num_pixels = H * W
            
            # Kompresija u memoriju
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=quality)
            num_bits = buffer.tell() * 8
            bpp = num_bits / num_pixels
            
            # Rekonstrukcija
            buffer.seek(0)
            img_rec = Image.open(buffer).convert("RGB")
            
            # Konverzija u tenzore za metrike
            x     = transforms.ToTensor()(img).unsqueeze(0)
            x_hat = transforms.ToTensor()(img_rec).unsqueeze(0)
            
            psnr_list.append(calc_psnr(x, x_hat))
            bpp_list.append(bpp)
            msssim_list.append(calc_msssim(x, x_hat))
        
        avg_psnr   = sum(psnr_list) / len(psnr_list)
        avg_bpp    = sum(bpp_list) / len(bpp_list)
        avg_msssim = sum(msssim_list) / len(msssim_list)
        
        print(f"    PSNR={avg_psnr:.2f} dB  BPP={avg_bpp:.4f}  MS-SSIM={avg_msssim:.4f}")
        
        results.append({
            "koder": "jpeg",
            "quality": quality,
            "psnr": round(avg_psnr, 4),
            "bpp": round(avg_bpp, 4),
            "ms_ssim": round(avg_msssim, 4)
        })
    
    return results

# ── Glavni dio ─────────────────────────────────────────────
images = sorted([
    os.path.join(KODAK_DIR, f)
    for f in os.listdir(KODAK_DIR)
    if f.endswith(".png")
])

all_results = []

print("=" * 50)
print("Scale Hyperprior (Ballé 2018)")
print("=" * 50)
all_results += evaluate_model("scale_hyperprior", None, images, QUALITY_LEVELS)

print("\n" + "=" * 50)
print("Minnen2018 (Joint Autoregressive)")
print("=" * 50)
all_results += evaluate_model("minnen2018", None, images, QUALITY_LEVELS)

print("\n" + "=" * 50)
print("JPEG (baseline)")
print("=" * 50)
# JPEG quality vrijednosti koje daju sličan BPP opseg kao naučeni koderi
JPEG_QUALITIES = [10, 20, 30, 50, 70, 90]
all_results += evaluate_jpeg(images, JPEG_QUALITIES)

# ── Spremi rezultate ───────────────────────────────────────
df = pd.DataFrame(all_results)
df.to_csv("results/baseline_results.csv", index=False)

print("\n" + "=" * 50)
print("Gotovo! Rezultati snimljeni u results/baseline_results.csv")
print(df.to_string(index=False))
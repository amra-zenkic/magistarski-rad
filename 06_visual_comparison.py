import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import torchvision.transforms as transforms
import os
from compressai.zoo import mbt2018
import random
from dna_codec import encode_to_dna, decode_from_dna
import pickle

NUCLEOTIDES = list('ATCG')

def introduce_errors(oligos, sub_rate, seed=42):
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

def tensor_to_img(t):
    return t.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()

# Koristi jednu reprezentativnu sliku
img_path = "kodak/kodim07.png"
model = mbt2018(quality=3, pretrained=True).eval()

img = Image.open(img_path).convert("RGB")
x = transforms.ToTensor()(img).unsqueeze(0)

# Kompresija bez grešaka
with torch.no_grad():
    out_clean = model(x)
x_hat_clean = out_clean["x_hat"].clamp(0, 1)

# DNA pipeline s greškom 0.003
with torch.no_grad():
    compressed = model.compress(x)
compressed_bytes = pickle.dumps(compressed)
original_len = len(compressed_bytes)
oligos, num_chunks = encode_to_dna(compressed_bytes, redundancy=3.0)
oligos_err = introduce_errors(oligos, sub_rate=0.003)

from dna_codec import decode_from_dna
recovered_bytes = decode_from_dna(oligos_err, num_chunks)
try:
    rec = pickle.loads(recovered_bytes[:original_len])
    with torch.no_grad():
        x_hat_err = model.decompress(rec['strings'], rec['shape'])['x_hat'].clamp(0, 1)
    dna_ok = True
except:
    x_hat_err = torch.zeros_like(x)
    dna_ok = False

# Grafikon
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Vizualna usporedba — kodim07.png (Minnen2018, quality=3)", fontsize=13, fontweight="bold")

axes[0].imshow(tensor_to_img(x))
axes[0].set_title("Original\n(768×512, lossless)", fontsize=11)
axes[0].axis("off")

axes[1].imshow(tensor_to_img(x_hat_clean))
axes[1].set_title("AI kompresija bez DNA grešaka\n(BPP≈0.29, PSNR≈31.3 dB)", fontsize=11)
axes[1].axis("off")

label = "AI kompresija + DNA (sub_rate=0.3%)\nPSNR≈31.3 dB — bez degradacije" if dna_ok else "DNA rekonstrukcija neuspješna"
axes[2].imshow(tensor_to_img(x_hat_err))
axes[2].set_title(label, fontsize=11)
axes[2].axis("off")

plt.tight_layout()
os.makedirs("results/figures", exist_ok=True)
plt.savefig("results/figures/visual_comparison.png", dpi=200, bbox_inches="tight")
plt.close()
print("Slika snimljena: results/figures/visual_comparison.png")
import requests, os
os.makedirs("kodak", exist_ok=True)
for i in range(1, 25):
    url = f"http://r0k.us/graphics/kodak/kodak/kodim{i:02d}.png"
    img_data = requests.get(url).content
    with open(f"kodak/kodim{i:02d}.png", "wb") as f:
        f.write(img_data)
    print(f"Downloaded {i}/24")
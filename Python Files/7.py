import cv2, numpy as np, matplotlib.pyplot as plt
from PIL import Image
from collections import Counter

# ---------- Lossless: Huffman + RLE ----------
def huffman_size(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).flatten()
    freq = Counter(gray)
    return sum(freq.values()) * np.log2(len(freq))  # Approx. bit size

def rle_size(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).flatten()
    return len([(k, len(list(g))) for k, g in __import__('itertools').groupby(gray)])

# ---------- Lossy: JPEG ----------
def jpeg_compress(img, q=80):
    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save("compressed.jpg", "JPEG", quality=q)
    return cv2.imread("compressed_image.jpg")

# ---------- Main ----------
img = cv2.imread("../Images/1.tif")
jpeg_img = jpeg_compress(img, 80)

print(f"Huffman Size ≈ {huffman_size(img):.0f} bits")
print(f"RLE Size ≈ {rle_size(img)} runs")
print("JPEG Compressed Image Saved")

# ---------- Display ----------
plt.figure(figsize=(12,4))
for i, (im, title) in enumerate([(img,"Original Image"),(jpeg_img,"JPEG Compressed Image"),(img,"Original Image")],1):
    plt.subplot(1,3,i)
    plt.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    plt.title(title); plt.axis('off')
plt.show()

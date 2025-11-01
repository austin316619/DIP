import cv2, numpy as np, matplotlib.pyplot as plt

# --- Helper to show multiple images ---
def show(images, titles, rows, cols, size=(10,8)):
    plt.figure(figsize=size)
    for i, (img, t) in enumerate(zip(images, titles), 1):
        plt.subplot(rows, cols, i)
        plt.imshow(img, cmap='gray'), plt.title(t, fontsize=10), plt.axis('off')
    plt.tight_layout(pad=2), plt.show()

# --- Load Image & Kernels ---
img = cv2.imread('../Images/6.png', 0)
k = np.ones((5,5), np.uint8)
k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (5,5))

# --- Morphological Operations (auto via dict) ---
ops = {
    "Erosion": cv2.erode(img, k),
    "Dilation": cv2.dilate(img, k),
    "Opening": cv2.morphologyEx(img, cv2.MORPH_OPEN, k),
    "Closing": cv2.morphologyEx(img, cv2.MORPH_CLOSE, k),
    "Morphological Gradient": cv2.morphologyEx(img, cv2.MORPH_GRADIENT, k)
}

# --- Display all ---
show([img, *ops.values()],
     ["Original Image", *ops.keys()],
     2, 3)

# --- Dilation with cross-shaped kernel ---
show([cv2.dilate(img, k_cross)],
     ["Dilation with Cross-shaped Kernel"],
     1, 1, (6,6))

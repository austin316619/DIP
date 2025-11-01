# pip install opencv-python-headless matplotlib
import cv2, numpy as np, matplotlib.pyplot as plt

def show_filter_comparison(img_path, filter_func, title):
    img = cv2.imread(img_path)
    if img is None: raise FileNotFoundError(f"Cannot read {img_path}")
    filtered = filter_func(img)

    plt.figure(figsize=(8,4))
    for i, (im, t) in enumerate([(img, "Original Image"), (filtered, title)]):
        plt.subplot(1,2,i+1)
        plt.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        plt.title(t); plt.axis('off')
    plt.tight_layout(); plt.show()

filters = {
    "Averaging Filter": lambda img: cv2.blur(img, (5,5)),
    "Gaussian Smoothing": lambda img: cv2.GaussianBlur(img, (5,5), 1.0),
    "Sharpening Filter": lambda img: cv2.filter2D(
        img, -1, np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]]))
}

image_paths = ['Images/3.png', 'Images/2.tif', 'Images/1.tif']

for (name, func), path in zip(filters.items(), image_paths):
    show_filter_comparison(path, func, name)


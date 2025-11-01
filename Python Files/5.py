import cv2, numpy as np, matplotlib.pyplot as plt

def show(imgs, titles):
    for i, (img, title) in enumerate(zip(imgs, titles), 1):
        plt.subplot(1, len(imgs), i)
        plt.imshow(img, cmap='gray')
        plt.title(title)
        plt.axis('off')
    plt.tight_layout(), plt.show()

img = cv2.imread('../Images/5.jpeg', 0)
edges = cv2.Canny(img, 100, 200)
_, th_global = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
th_adapt = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 11, 2)

show([edges, th_global, th_adapt], ['Canny Edge Detection', 'Global Thresholding', 'Adaptive Thresholding'])

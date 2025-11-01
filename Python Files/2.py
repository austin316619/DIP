# pip install opencv-python-headless matplotlib
import cv2, matplotlib.pyplot as plt

def show_hist_eq(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None: raise FileNotFoundError("Image not found!")
    eq = cv2.equalizeHist(img)

    def hist(x): return cv2.calcHist([x], [0], None, [256], [0, 256])

    titles = ['Original', 'Histogram of original image', 'Equalized', 'Histogram of Equalized image']
    data = [img, hist(img), eq, hist(eq)]

    plt.figure(figsize=(10,5))
    for i,(t,d) in enumerate(zip(titles,data)):
        plt.subplot(2,2,i+1)
        (plt.imshow(d,cmap='gray'), plt.axis('off')) if i%2==0 else plt.plot(d)
        plt.title(t)
    plt.tight_layout(); plt.show()

# Example call
show_hist_eq('../Images/2.tif')

import cv2, numpy as np, matplotlib.pyplot as plt

def show(imgs, titles):
    plt.figure(figsize=(10,4))
    for i, (img, t) in enumerate(zip(imgs, titles), 1):
        plt.subplot(1, len(imgs), i)
        plt.imshow(img, cmap='gray')
        plt.title(t); plt.axis('off')
    plt.tight_layout(); plt.show()

def add_noise(path, sigma=25):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    noise = np.random.normal(0, sigma, img.shape).astype(np.uint8)
    noisy = cv2.add(img, noise)
    cv2.imwrite('noisy.jpg', noisy)
    show([img, noisy], ['Original', 'Noisy'])
    return 'noisy.jpg'

def spatial_filter(path):
    img = cv2.imread(path)
    show([cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
          cv2.cvtColor(cv2.GaussianBlur(img,(5,5),0), cv2.COLOR_BGR2RGB),
          cv2.cvtColor(cv2.medianBlur(img,5), cv2.COLOR_BGR2RGB)],
         ['Noisy','Gaussian Blur','Median Filter'])

def freq_filter(path):
    img = cv2.imread(path, 0)
    dft = np.fft.fftshift(cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT))
    r, c = img.shape; mask = np.ones((r, c, 2), np.uint8)
    cv2.circle(mask, (c//2, r//2), 30, 0, -1)
    f_ishift = np.fft.ifftshift(dft * mask)
    img_back = cv2.magnitude(*cv2.idft(f_ishift)[:,:, :2].transpose(2,0,1))
    show([img, img_back], ['Noisy', 'Frequency Domain Filtered Image'])

if __name__ == "__main__":
    noisy = add_noise('../Images/4.jpg')
    spatial_filter(noisy)
    freq_filter(noisy)

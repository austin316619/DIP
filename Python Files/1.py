# pip install opencv-python-headless Pillow
import cv2, numpy as np
from PIL import Image

# --- Load image ---
cv_img = cv2.imread('../Images/1.tif')
pil_img = Image.open('../Images/1.tif')
h, w = cv_img.shape[:2]

# --- Utility functions ---
def transform(img_cv, img_pil, op, val=None):
    if op == 'resize':
        size = val or (200, 200)
        return cv2.resize(img_cv, size), img_pil.resize(size)
    if op == 'crop':
        box = val or (50, 50, 300, 300)
        l, t, r, b = box
        return img_cv[t:b, l:r], img_pil.crop(box)
    if op == 'rotate':
        ang = val or 45
        M = cv2.getRotationMatrix2D((w/2, h/2), ang, 1)
        return cv2.warpAffine(img_cv, M, (w, h)), img_pil.rotate(ang)
    if op == 'zoom':
        f = val or 1.5
        return cv2.resize(img_cv, None, fx=f, fy=f), img_pil.resize((int(w*f), int(h*f)))
    if op == 'shrink':
        f = val or 0.5
        return cv2.resize(img_cv, None, fx=f, fy=f), img_pil.resize((int(w*f), int(h*f)))
    if op == 'flip':
        code = val or 1
        flip_pil = img_pil.transpose(Image.FLIP_LEFT_RIGHT if code==1 else Image.FLIP_TOP_BOTTOM)
        return cv2.flip(img_cv, code), flip_pil

# --- All transformations ---
ops = [
    ('Resized', 'resize'),
    ('Cropped', 'crop'),
    ('Rotated', 'rotate'),
    ('Zoomed', 'zoom'),
    ('Shrunk', 'shrink'),
    ('Flipped Horizontal', 'flip'),
    ('Flipped Vertical', ('flip', 0))
]

# --- Display results ---
for name, op in ops:
    if isinstance(op, tuple): out, _ = transform(cv_img, pil_img, op[0], op[1])
    else: out, _ = transform(cv_img, pil_img, op)
    cv2.imshow(name, out)

cv2.waitKey(0)
cv2.destroyAllWindows()

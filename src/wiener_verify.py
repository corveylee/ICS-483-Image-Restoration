"""Compare the from-scratch Wiener filter with scikit-image.
 
Run: python src/verify.py
"""
import numpy as np
from skimage import restoration
 
from classical import wiener
from degrade import gaussian_kernel
 
 
def main():
    y = np.random.default_rng(0).random((256, 256))
    for blur_std, K in [(1, 0.001), (2, 0.01), (3, 0.1)]:
        # reg=[[1]] makes the library use the same constant regularizer
        reference = restoration.wiener(
            y, gaussian_kernel(blur_std), balance=K,
            reg=np.ones((1, 1)), clip=False)
        diff = np.abs(wiener(y, blur_std, K) - reference).max()
        print(f"blur {blur_std}, K {K}: max difference {diff:.2e}")
 
 
if __name__ == "__main__":
    main()
 
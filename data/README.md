# Data

This folder holds the test images. **The images are not included in this repository.** Download them
yourself using the instructions below.

## Dataset

**BSD68** is a standard 68-image benchmark of natural photographs for image denoising, drawn from the
Berkeley Segmentation Dataset (Martin et al., *A database of human segmented natural images and its
application to evaluating segmentation algorithms*, ICCV 2001). The images are not redistributed here
because the dataset has its own terms of use.

## Getting the images

BSD68 is commonly distributed in the `testsets` folder of the DnCNN repository
(<https://github.com/cszn/DnCNN>), where it appears as `Set68`. Download it from there, or from the
original Berkeley dataset page, and place the 68 images in:

```
data/clean/Set68/
```

Names are expected to sort in a consistent order (for example `test001.png` to `test068.png`). Any common
image format is accepted (`.png`, `.jpg`, `.bmp`, `.tif`). Color images are converted to grayscale on loading.

## Generating the degraded images

Run from the repository root:

```bash
python src/degrade.py
```

This reads `data/clean/Set68/` and writes the following folders. Each image is center-cropped to 256×256.

```
data/degraded/Set68/
  clean/              the cropped ground-truth images
  noise15/  noise25/  noise50/
  blur1/    blur2/    blur3/
  blur2_noise15/  blur2_noise25/
```

To make the same set for another folder of images, use `--input` and `--output`, for example
`python src/degrade.py --input data/clean/MyImages --output data/degraded/MyImages`.

## Format

Every file is a NumPy array (`.npy`) of type `float32` with shape `(256, 256)` and values nominally in
`[0, 1]`. Noisy images are deliberately **not clipped**, so values can fall slightly outside that range.
Use `src/npy_to_jpg.py` if you want to view them as pictures; the JPG versions are clipped and lossy, so
never compute scores from them.

## Reproducibility

Degradations are fully deterministic:

- Blur is a Gaussian kernel with circular (wrap-around) boundaries.
- Noise is Gaussian, with the seed derived from the image name and condition, so regenerating the data gives
  identical files on any machine.

| Group | Settings |
| --- | --- |
| Noise only | σ = 15, 25, 50 (on a 0–255 scale) |
| Blur only | Gaussian blur, std = 1, 2, 3 px, plus noise σ = 2.55 |
| Blur + noise | Gaussian blur std = 2 px, with σ = 15 or 25 |

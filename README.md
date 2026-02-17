# Image Denoising (Flask + TensorFlow)

Simple web app to upload an image, optionally add Gaussian noise, and denoise it using a trained TensorFlow/Keras model.

## Run locally

1. Create/activate a virtual environment (Python 3.8+ recommended).
2. Install deps:

```bash
pip install -r requirements.txt
```

3. Start the server:

```bash
python app.py
```

Open: http://127.0.0.1:5000

## Model

The app loads the model from:

- `models/denoiser_best/best.keras`

If you don’t want to version model weights on GitHub, add the `models/` weights to `.gitignore` and download them separately.

## Notes

- `data/` is intentionally ignored (it’s ~GBs).
- `uploads/` is created at runtime and ignored.

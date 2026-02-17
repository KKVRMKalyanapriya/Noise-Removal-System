import os
import numpy as np
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from PIL import Image
import tensorflow as tf
import io
import base64
from skimage.util import random_noise
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
IMG_SIZE = 128
MODEL_PATH = 'models/denoiser_best/best.keras'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

model = None

# Load model
def load_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("❌ Trained model not found at models/denoiser_best/best.keras")
        print("🔄 Loading model...")
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print("✅ Model loaded successfully.")

# File validation
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Preprocess image
def preprocess_image(image_path, add_noise=False, noise_var=0.01):
    img = Image.open(image_path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    img_array = np.array(img) / 255.0

    if add_noise:
        img_array = random_noise(img_array, mode='gaussian', var=noise_var)
        img_array = np.clip(img_array, 0, 1)

    return img_array.reshape(1, IMG_SIZE, IMG_SIZE, 3), img

# Run model
def denoise_image(img_array):
    load_model()
    denoised = model.predict(img_array)[0]
    denoised = np.clip(denoised * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(denoised)

# Convert to base64
def image_to_base64(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/denoise', methods=['POST'])
def denoise():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '' or not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file'}), 400

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
        file.save(filepath)

        add_noise = request.form.get('add_noise') == 'true'
        noise_level = float(request.form.get('noise_level', 0.01))

        # Preprocess and denoise
        img_array, original_img = preprocess_image(filepath, add_noise, noise_level)
        denoised_img = denoise_image(img_array)

        # Convert for display
        noisy_base64 = image_to_base64(original_img)
        denoised_base64 = image_to_base64(denoised_img)

        # Metrics
        noisy_np = np.array(original_img.resize((IMG_SIZE, IMG_SIZE))).astype(np.float32)
        denoised_np = np.array(denoised_img).astype(np.float32)
        psnr_val = psnr(noisy_np, denoised_np, data_range=255)
        ssim_val = ssim(noisy_np, denoised_np, channel_axis=-1, data_range=255)

        os.remove(filepath)

        return jsonify({
            'noisy': noisy_base64,
            'denoised': denoised_base64,
            'psnr': float(round(psnr_val, 2)),
            'ssim': float(round(ssim_val, 3))
        })

    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

if __name__ == '__main__':
    print("🚀 Starting server at http://127.0.0.1:5000")
    app.run(debug=True, port=5000, threaded=True)

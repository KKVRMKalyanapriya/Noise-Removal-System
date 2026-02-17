document.addEventListener('DOMContentLoaded', function () {
    // Elements
    const form = document.getElementById('upload-form');
    const fileUpload = document.getElementById('file-upload');
    const dropArea = document.getElementById('drop-area');
    const browseBtn = document.getElementById('browse-btn');
    const fileInfo = document.getElementById('file-info');
    const processBtn = document.getElementById('process-btn');
    const loading = document.getElementById('loading');
    const results = document.getElementById('results');
    const noisyImage = document.getElementById('noisy-image');
    const denoisedImage = document.getElementById('denoised-image');
    const downloadBtn = document.getElementById('download-btn');
    const compareToggle = document.getElementById('compare-toggle');
    const imageComparison = document.getElementById('image-comparison');
    const comparisonDivider = document.getElementById('comparison-divider');
    const comparisonSlider = document.getElementById('comparison-slider');
    const metricsDisplay = document.getElementById('metrics'); // 🆕 Added

    let isComparing = false;
    let isDragging = false;

    function initUI() {
        updateDividerPosition(50);
        comparisonDivider.style.left = '50%';
    }

    function handleFileSelect(e) {
        const file = e.target.files[0];
        if (file) validateAndPreviewFile(file);
    }

    function handleDragOver(e) {
        e.preventDefault();
        dropArea.classList.add('active');
    }

    function handleDragLeave(e) {
        e.preventDefault();
        dropArea.classList.remove('active');
    }

    function handleDrop(e) {
        e.preventDefault();
        dropArea.classList.remove('active');
        if (e.dataTransfer.files.length > 0) {
            fileUpload.files = e.dataTransfer.files;
            validateAndPreviewFile(e.dataTransfer.files[0]);
        }
    }

    function validateAndPreviewFile(file) {
        if (!file.type.match('image/jpeg|image/png|image/jpg')) {
            showNotification('Please upload a JPG or PNG image', 'error');
            resetFileInput();
            return;
        }

        if (file.size > 5 * 1024 * 1024) {
            showNotification('File size exceeds 5MB limit', 'error');
            resetFileInput();
            return;
        }

        fileInfo.textContent = `${file.name} (${formatFileSize(file.size)})`;
        processBtn.disabled = false;
        showImagePreview(file);
    }

    function formatFileSize(bytes) {
        return bytes < 1024
            ? bytes + ' bytes'
            : bytes < 1048576
            ? (bytes / 1024).toFixed(1) + ' KB'
            : (bytes / 1048576).toFixed(1) + ' MB';
    }

    function resetFileInput() {
        fileUpload.value = '';
        fileInfo.textContent = 'Supported formats: JPG, PNG';
        processBtn.disabled = true;
    }

    function showImagePreview(file) {
        const reader = new FileReader();
        reader.onload = function (e) {
            dropArea.style.backgroundImage = `url(${e.target.result})`;
            dropArea.style.backgroundSize = 'contain';
            dropArea.style.backgroundRepeat = 'no-repeat';
            dropArea.style.backgroundPosition = 'center';
            dropArea.classList.add('has-preview');
            const dropContent = dropArea.querySelector('.drop-area-content');
            dropContent.style.backgroundColor = 'rgba(255,255,255,0.7)';
            dropContent.style.backdropFilter = 'blur(3px)';
            dropContent.style.padding = '15px';
            dropContent.style.borderRadius = '8px';
        };
        reader.readAsDataURL(file);
    }

    function processImage(e) {
        e.preventDefault();

        if (!fileUpload.files.length) {
            showNotification('Please select an image to upload', 'error');
            return;
        }

        loading.classList.remove('hidden');
        processBtn.disabled = true;
        results.classList.add('hidden');
        metricsDisplay.innerHTML = ''; // 🧼 Clear old metrics
        resetDropAreaStyling();

        const formData = new FormData();
        formData.append('file', fileUpload.files[0]);
        formData.append('add_noise', document.getElementById('add-noise').checked);
        const noiseLevelSlider = document.getElementById('noise-level');
        if (noiseLevelSlider) {
            formData.append('noise_level', parseFloat(noiseLevelSlider.value));
        }

        fetch('/denoise', {
            method: 'POST',
            body: formData
        })
            .then((res) => {
                if (!res.ok) throw new Error('Request failed');
                return res.json();
            })
            .then((data) => {
                loading.classList.add('hidden');

                noisyImage.src = `data:image/png;base64,${data.noisy}`;
                denoisedImage.src = `data:image/png;base64,${data.denoised}`;
                results.classList.remove('hidden');

                // ✅ Display metrics
                metricsDisplay.textContent = `PSNR: ${data.psnr} dB, SSIM: ${data.ssim}`;

                resetForm();
                initUI();
                results.scrollIntoView({ behavior: 'smooth' });
            })
            .catch((err) => {
                console.error(err);
                showNotification('An error occurred while processing the image', 'error');
                loading.classList.add('hidden');
                processBtn.disabled = false;
            });
    }

    function resetDropAreaStyling() {
        dropArea.style.backgroundImage = 'none';
        dropArea.classList.remove('has-preview');
        const dropContent = dropArea.querySelector('.drop-area-content');
        dropContent.style.backgroundColor = '';
        dropContent.style.backdropFilter = '';
        dropContent.style.padding = '';
        dropContent.style.borderRadius = '';
    }

    function resetForm() {
        resetFileInput();
        document.getElementById('add-noise').checked = false;
    }

    function updateDividerPosition(percent) {
        comparisonDivider.style.left = `${percent}%`;
        const first = imageComparison.querySelector('.comparison-item:first-child');
        const second = imageComparison.querySelector('.comparison-item:last-child');
        first.style.clipPath = `inset(0 ${100 - percent}% 0 0)`;
        second.style.clipPath = `inset(0 0 0 ${percent}%)`;
    }

    function handleSliderChange(e) {
        updateDividerPosition(e.target.value);
    }

    function handleDividerMouseDown(e) {
        e.preventDefault();
        isDragging = true;
        document.addEventListener('mousemove', handleDividerMouseMove);
        document.addEventListener('mouseup', handleDividerMouseUp);
        document.addEventListener('touchmove', handleDividerTouchMove);
        document.addEventListener('touchend', handleDividerTouchEnd);
    }

    function handleDividerMouseMove(e) {
        if (!isDragging) return;
        updateDividerFromEvent(e);
    }

    function handleDividerTouchMove(e) {
        if (!isDragging || !e.touches[0]) return;
        updateDividerFromEvent(e.touches[0]);
    }

    function updateDividerFromEvent(e) {
        const rect = imageComparison.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const percent = (x / rect.width) * 100;
        const bounded = Math.max(0, Math.min(100, percent));
        updateDividerPosition(bounded);
        comparisonSlider.value = bounded;
    }

    function handleDividerMouseUp() {
        isDragging = false;
        document.removeEventListener('mousemove', handleDividerMouseMove);
        document.removeEventListener('mouseup', handleDividerMouseUp);
    }

    function handleDividerTouchEnd() {
        isDragging = false;
        document.removeEventListener('touchmove', handleDividerTouchMove);
        document.removeEventListener('touchend', handleDividerTouchEnd);
    }

    function toggleComparisonView() {
        isComparing = !isComparing;
        const items = imageComparison.querySelectorAll('.comparison-item');

        if (isComparing) {
            imageComparison.style.flexDirection = 'row';
            comparisonDivider.style.display = 'none';
            items.forEach(item => {
                item.style.clipPath = 'none';
                item.style.width = '50%';
            });
            document.querySelector('.comparison-slider-container').style.display = 'none';
            compareToggle.innerHTML = '<i class="fas fa-sliders-h"></i>';
            compareToggle.title = 'Switch to slider view';
        } else {
            imageComparison.style.flexDirection = 'row';
            comparisonDivider.style.display = 'flex';
            items.forEach(item => item.style.width = '100%');
            updateDividerPosition(50);
            comparisonSlider.value = 50;
            document.querySelector('.comparison-slider-container').style.display = 'block';
            compareToggle.innerHTML = '<i class="fas fa-columns"></i>';
            compareToggle.title = 'Switch to side-by-side view';
        }
    }

    function downloadDenoisedImage() {
        if (!denoisedImage.src) return;
        const link = document.createElement('a');
        link.download = 'denoised_image.png';
        link.href = denoisedImage.src;
        link.click();
    }

    function showNotification(message, type = 'info') {
        let notification = document.querySelector('.notification');
        if (!notification) {
            notification = document.createElement('div');
            notification.className = 'notification';
            document.body.appendChild(notification);
            notification.style = `
                position: fixed;
                bottom: 20px;
                right: 20px;
                padding: 15px 20px;
                border-radius: 6px;
                box-shadow: 0 4px 12px rgba(0,0,0,0.15);
                z-index: 1000;
                transition: all 0.3s ease;
                opacity: 0;
                transform: translateY(20px);
            `;
        }

        switch (type) {
            case 'error':
                notification.style.backgroundColor = '#f8d7da';
                notification.style.color = '#721c24';
                notification.style.borderLeft = '4px solid #dc3545';
                break;
            case 'success':
                notification.style.backgroundColor = '#d4edda';
                notification.style.color = '#155724';
                notification.style.borderLeft = '4px solid #28a745';
                break;
            default:
                notification.style.backgroundColor = '#e7f5ff';
                notification.style.color = '#0c63e4';
                notification.style.borderLeft = '4px solid #0d6efd';
        }

        notification.textContent = message;
        notification.style.opacity = '1';
        notification.style.transform = 'translateY(0)';

        setTimeout(() => {
            notification.style.opacity = '0';
            notification.style.transform = 'translateY(20px)';
            setTimeout(() => notification.remove(), 300);
        }, 3000);
    }

    // Event listeners
    fileUpload.addEventListener('change', handleFileSelect);
    browseBtn.addEventListener('click', () => fileUpload.click());
    dropArea.addEventListener('dragover', handleDragOver);
    dropArea.addEventListener('dragleave', handleDragLeave);
    dropArea.addEventListener('drop', handleDrop);
    form.addEventListener('submit', processImage);
    comparisonSlider.addEventListener('input', handleSliderChange);
    comparisonDivider.addEventListener('mousedown', handleDividerMouseDown);
    comparisonDivider.addEventListener('touchstart', handleDividerMouseDown);
    compareToggle.addEventListener('click', toggleComparisonView);
    downloadBtn.addEventListener('click', downloadDenoisedImage);

    initUI();
});

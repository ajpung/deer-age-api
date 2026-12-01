from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import timm
import numpy as np
import cv2
import base64
import io
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os
import traceback
import urllib.request
from datetime import datetime
import glob
import deer_vit

# Cap CPU threads. In a container, os.cpu_count() reports the host's cores, not
# the service's allowance, so PyTorch/OpenCV default to far too many threads and
# thrash. Tune with the TORCH_THREADS variable on Railway without a code change.
TORCH_THREADS = int(os.environ.get('TORCH_THREADS', '2'))
torch.set_num_threads(TORCH_THREADS)
torch.set_num_interop_threads(1)
cv2.setNumThreads(TORCH_THREADS)
try:
    _affinity = len(os.sched_getaffinity(0))
except AttributeError:
    _affinity = None
print(f"CPU: os.cpu_count={os.cpu_count()} affinity={_affinity} "
      f"torch threads={torch.get_num_threads()} (TORCH_THREADS={TORCH_THREADS})")

app = Flask(__name__)
CORS(app, origins="*")


class GradCAM:
    def __init__(self, model, model_type="jawbone"):
        self.model = model
        self.model_type = model_type
        self.target_layer = None
        self.gradients = None
        self.activations = None

        if model_type == "trailcam":
            try:
                for name, module in self.model.named_modules():
                    if isinstance(module, nn.Conv2d):
                        self.target_layer = module
                print(f"TrailCam: Using automatic target layer selection")
            except Exception as e:
                print(f"TrailCam: Failed to select layer: {e}")
        else:
            self._use_automatic_selection()

        if self.target_layer is not None:
            self.target_layer.register_forward_hook(self.save_activation)
            self.target_layer.register_full_backward_hook(self.save_gradient)

    def _use_automatic_selection(self):
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                self.target_layer = module
        print(f"{self.model_type}: Using automatic target layer selection")

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_cam(self, input_tensor, class_idx):
        if self.target_layer is None:
            return None

        try:
            self.model.eval()
            output = self.model(input_tensor)
            self.model.zero_grad()
            output[0, class_idx].backward(retain_graph=True)

            if self.gradients is None or self.activations is None:
                return None

            gradients = self.gradients.cpu().data.numpy()[0]
            activations = self.activations.cpu().data.numpy()[0]

            weights = np.mean(gradients, axis=(1, 2))
            cam = np.zeros(activations.shape[1:], dtype=np.float32)

            for i, w in enumerate(weights):
                cam += w * activations[i]

            cam = np.maximum(cam, 0)
            if cam.max() > 0:
                cam = cam / cam.max()

            input_height, input_width = input_tensor.shape[2], input_tensor.shape[3]
            cam = cv2.resize(cam, (input_width, input_height))

            return cam
        except Exception as e:
            print(f"GradCAM error: {e}")
            return None


class DeerAnalyzer:
    def __init__(self, checkpoint_path, model_name):
        print(f"Loading {model_name} ensemble...")
        self.model_name = model_name
        self.checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        if 'model_architecture' in self.checkpoint:
            single_arch = self.checkpoint['model_architecture']
            num_models = self.checkpoint['num_models']
            self.architectures = [single_arch] * num_models
            self.num_classes = self.checkpoint['num_classes']
            self.input_size = (224, 224)
            self.label_mapping = self.checkpoint['label_mapping']
            self.state_dicts = self.checkpoint['model_state_dicts']
            self.cv_scores = self.checkpoint['cv_scores']
        elif 'architectures_used' in self.checkpoint:
            self.architectures = self.checkpoint['architectures_used']
            self.num_classes = self.checkpoint['num_classes']
            self.input_size = self.checkpoint['input_size']
            self.label_mapping = self.checkpoint['label_mapping']
            self.state_dicts = self.checkpoint['model_state_dicts']
            self.cv_scores = self.checkpoint['cv_scores']
        else:
            raise ValueError(f"Unknown checkpoint format for {model_name}")

        if isinstance(self.input_size, list):
            self.input_size = tuple(self.input_size)

        self.models = []
        self._load_models()

        scores_array = np.array(self.cv_scores)
        self.weights = np.exp(scores_array / 20)
        self.weights = self.weights / self.weights.sum()

        print(f"Loaded {model_name} ensemble with {len(self.models)} models")

    def _load_models(self):
        for i, (arch, state_dict) in enumerate(zip(self.architectures, self.state_dicts)):
            model = timm.create_model(arch, pretrained=False, num_classes=self.num_classes)

            if hasattr(model, 'fc'):
                in_features = model.fc.in_features
                model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, self.num_classes))
            elif hasattr(model, 'classifier'):
                if hasattr(model.classifier, 'in_features'):
                    in_features = model.classifier.in_features
                    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, self.num_classes))

            model.load_state_dict(state_dict, strict=True)
            model.eval()
            self.models.append(model)

    def preprocess_image(self, image_data):
        if ',' in image_data:
            image_data = image_data.split(',')[1]

        image_bytes = base64.b64decode(image_data)
        image_array = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("Could not decode image")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_filename = f"/tmp/{self.model_name}_raw_received_{timestamp}.png"
        Image.fromarray(img).save(raw_filename)
        print(f"DEBUG: Saved raw received image: {raw_filename}")

        img_resized = cv2.resize(img, (self.input_size[1], self.input_size[0]))
        original_image = img_resized.copy()

        if img_resized.max() > 1.0:
            img_resized = img_resized / 255.0

        img_tensor = torch.FloatTensor(img_resized).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_normalized = (img_tensor - mean) / std

        return img_normalized.unsqueeze(0), original_image

    def generate_heatmap(self, input_tensor, predicted_class, original_image):
        try:
            best_model_idx = np.argmax(self.cv_scores)
            best_model = self.models[best_model_idx]

            grad_cam = GradCAM(best_model, self.model_name)
            heatmap = grad_cam.generate_cam(input_tensor, predicted_class)

            if heatmap is None:
                print(f"ERROR: GradCAM failed for {self.model_name}")
                return None

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            overlay = self.create_processed_heatmap_overlay(original_image, heatmap)
            overlay_filename = f"/tmp/{self.model_name}_overlay_{timestamp}.png"
            Image.fromarray(overlay).save(overlay_filename)

            overlay_pil = Image.fromarray(overlay)
            buffer = io.BytesIO()
            overlay_pil.save(buffer, format='PNG')
            heatmap_base64 = base64.b64encode(buffer.getvalue()).decode()

            return heatmap_base64

        except Exception as e:
            print(f"Heatmap generation error: {e}")
            return None

    def create_processed_heatmap_overlay(self, original_image, heatmap):
        heatmap_thresh = np.copy(heatmap)
        heatmap_thresh[heatmap_thresh < 0.001] = 0

        if heatmap_thresh.max() > 0:
            heatmap_thresh = heatmap_thresh / heatmap_thresh.max()

        heatmap_colored = cm.jet(heatmap_thresh)
        heatmap_colored_rgb = (heatmap_colored[:, :, :3] * 255).astype(np.uint8)

        alpha_channel = heatmap_thresh.copy()
        alpha_channel = (alpha_channel * 255).astype(np.uint8)

        adjusted_original = self.apply_brightness_contrast(original_image, 0, -50)

        overlay = adjusted_original.copy().astype(np.float32)
        mask = alpha_channel > 0

        if np.any(mask):
            alpha_norm = alpha_channel[mask].astype(np.float32) / 255.0
            base = overlay[mask] / 255.0
            blend = heatmap_colored_rgb[mask].astype(np.float32) / 255.0

            overlay_blend = np.zeros_like(base)
            dark_mask = base <= 0.5
            overlay_blend[dark_mask] = 2 * base[dark_mask] * blend[dark_mask]
            overlay_blend[~dark_mask] = 1 - 2 * (1 - base[~dark_mask]) * (1 - blend[~dark_mask])

            overlay[mask] = (base * (1 - alpha_norm[:, np.newaxis]) +
                             overlay_blend * alpha_norm[:, np.newaxis]) * 255

        return np.clip(overlay, 0, 255).astype(np.uint8)

    def apply_brightness_contrast(self, image, brightness=0, contrast=0):
        if contrast != 0:
            f = 131 * (contrast + 127) / (127 * (131 - contrast))
            alpha_c = f
            gamma_c = 127 * (1 - f)
            image = cv2.addWeighted(image, alpha_c, image, 0, gamma_c)

        return np.clip(image, 0, 255).astype(np.uint8)

    def analyze_image(self, image_data, include_heatmap=False):
        try:
            input_tensor, original_image = self.preprocess_image(image_data)

            ensemble_output = torch.zeros(1, self.num_classes)

            with torch.no_grad():
                for model, weight in zip(self.models, self.weights):
                    output = model(input_tensor)
                    ensemble_output += weight * F.softmax(output, dim=1)

            probabilities = ensemble_output[0]
            predicted_class = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_class].item()

            rating_mapping = {v: k for k, v in self.label_mapping.items()}
            predicted_age = rating_mapping[predicted_class]

            heatmap_base64 = None
            if include_heatmap:
                heatmap_base64 = self.generate_heatmap(input_tensor, predicted_class, original_image)

            return {
                'success': True,
                'age': float(predicted_age),
                'confidence': float(confidence),
                'heatmap_base64': heatmap_base64,
                'all_probabilities': probabilities.tolist()
            }

        except Exception as e:
            print(f"Analysis error: {e}")
            return {'success': False, 'error': str(e)}


class SingleModelAnalyzer:
    def __init__(self, checkpoint_path, model_name):
        print(f"Loading {model_name} single model...")
        self.model_name = model_name
        self.checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        if 'model_state_dict' not in self.checkpoint:
            raise ValueError(f"Invalid checkpoint format for {model_name}")

        self.model_arch = self.checkpoint['model_name']
        self.input_size = tuple(self.checkpoint['image_size'])

        unique_ages = sorted([1.5, 2.5, 3.5, 4.5, 5.5])
        self.label_mapping = {age: i for i, age in enumerate(unique_ages)}
        self.num_classes = len(unique_ages)

        print(f"Model: {self.model_arch}")
        print(f"Input size: {self.input_size}")
        print(f"Classes: {self.num_classes}")

        self.model = self._load_model()
        print(f"Loaded {model_name} successfully")

    def _load_model(self):
        if self.model_arch == 'efficientnet_b5':
            model = models.efficientnet_b5(weights=None)
        elif self.model_arch == 'efficientnet_b0':
            model = models.efficientnet_b0(weights=None)
        elif self.model_arch.startswith('resnet'):
            model_fn = getattr(models, self.model_arch)
            model = model_fn(weights=None)
        else:
            raise ValueError(f"Unknown architecture: {self.model_arch}")

        if hasattr(model, 'classifier'):
            if isinstance(model.classifier, nn.Sequential):
                original_features = model.classifier[-1].in_features
            else:
                original_features = model.classifier.in_features

            model.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(original_features, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.15),
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.075),
                nn.Linear(256, self.num_classes)
            )
        elif hasattr(model, 'fc'):
            original_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(original_features, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.15),
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.075),
                nn.Linear(256, self.num_classes)
            )

        model.load_state_dict(self.checkpoint['model_state_dict'], strict=True)
        model.eval()

        return model

    def preprocess_image(self, image_data):
        if ',' in image_data:
            image_data = image_data.split(',')[1]

        image_bytes = base64.b64decode(image_data)
        image_array = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("Could not decode image")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_filename = f"/tmp/{self.model_name}_raw_{timestamp}.png"
        Image.fromarray(img).save(raw_filename)
        print(f"DEBUG: Saved raw image: {raw_filename}, shape: {img.shape}")

        img_resized = cv2.resize(img, (self.input_size[1], self.input_size[0]))
        original_image = img_resized.copy()

        img_normalized = img_resized.astype(np.float32) / 255.0
        img_tensor = torch.FloatTensor(img_normalized).permute(2, 0, 1)

        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std

        return img_tensor.unsqueeze(0), original_image

    def generate_heatmap(self, input_tensor, predicted_class, original_image):
        try:
            grad_cam = GradCAM(self.model, self.model_name)
            heatmap = grad_cam.generate_cam(input_tensor, predicted_class)

            if heatmap is None:
                print(f"ERROR: GradCAM failed for {self.model_name}")
                return None

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            overlay = self.create_processed_heatmap_overlay(original_image, heatmap)
            overlay_filename = f"/tmp/{self.model_name}_overlay_{timestamp}.png"
            Image.fromarray(overlay).save(overlay_filename)
            print(f"DEBUG: Saved overlay: {overlay_filename}")

            overlay_pil = Image.fromarray(overlay)
            buffer = io.BytesIO()
            overlay_pil.save(buffer, format='PNG')
            heatmap_base64 = base64.b64encode(buffer.getvalue()).decode()

            return heatmap_base64

        except Exception as e:
            print(f"Heatmap error: {e}")
            traceback.print_exc()
            return None

    def create_processed_heatmap_overlay(self, original_image, heatmap):
        heatmap_thresh = np.copy(heatmap)
        heatmap_thresh[heatmap_thresh < 0.001] = 0

        if heatmap_thresh.max() > 0:
            heatmap_thresh = heatmap_thresh / heatmap_thresh.max()

        heatmap_colored = cm.jet(heatmap_thresh)
        heatmap_colored_rgb = (heatmap_colored[:, :, :3] * 255).astype(np.uint8)

        alpha_channel = heatmap_thresh.copy()
        alpha_channel = (alpha_channel * 255).astype(np.uint8)

        adjusted_original = self.apply_brightness_contrast(original_image, 0, -50)

        overlay = adjusted_original.copy().astype(np.float32)
        mask = alpha_channel > 0

        if np.any(mask):
            alpha_norm = alpha_channel[mask].astype(np.float32) / 255.0
            base = overlay[mask] / 255.0
            blend = heatmap_colored_rgb[mask].astype(np.float32) / 255.0

            overlay_blend = np.zeros_like(base)
            dark_mask = base <= 0.5
            overlay_blend[dark_mask] = 2 * base[dark_mask] * blend[dark_mask]
            overlay_blend[~dark_mask] = 1 - 2 * (1 - base[~dark_mask]) * (1 - blend[~dark_mask])

            overlay[mask] = (base * (1 - alpha_norm[:, np.newaxis]) +
                             overlay_blend * alpha_norm[:, np.newaxis]) * 255

        return np.clip(overlay, 0, 255).astype(np.uint8)

    def apply_brightness_contrast(self, image, brightness=0, contrast=0):
        if contrast != 0:
            f = 131 * (contrast + 127) / (127 * (131 - contrast))
            alpha_c = f
            gamma_c = 127 * (1 - f)
            image = cv2.addWeighted(image, alpha_c, image, 0, gamma_c)

        return np.clip(image, 0, 255).astype(np.uint8)

    def analyze_image(self, image_data, include_heatmap=False):
        try:
            input_tensor, original_image = self.preprocess_image(image_data)

            with torch.no_grad():
                output = self.model(input_tensor)
                probabilities = F.softmax(output, dim=1)[0]

            predicted_class = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_class].item()

            rating_mapping = {v: k for k, v in self.label_mapping.items()}
            predicted_age = rating_mapping[predicted_class]

            heatmap_base64 = None
            if include_heatmap:
                heatmap_base64 = self.generate_heatmap(input_tensor, predicted_class, original_image)

            return {
                'success': True,
                'age': float(predicted_age),
                'confidence': float(confidence),
                'heatmap_base64': heatmap_base64,
                'all_probabilities': probabilities.tolist()
            }

        except Exception as e:
            print(f"Analysis error: {e}")
            traceback.print_exc()
            return {'success': False, 'error': str(e)}


class ViTAnalyzer(SingleModelAnalyzer):
    """Trail-camera model: one DINOv3 ViT-B (vit_base_dinov3, 256 px), trained in
    the buck repo (experiments/2026-11-30_deploy_candidate). Same JSON response as
    SingleModelAnalyzer; preprocessing and heatmap come from deer_vit.py so the
    inputs match training exactly (INTER_AREA resize to 256, ImageNet norm)."""

    def __init__(self, checkpoint_path, model_name):
        print(f"Loading {model_name} ViT model...")
        self.model_name = model_name
        self.model = deer_vit.load(checkpoint_path)
        self.label_mapping = {age: i for i, age in enumerate(deer_vit.CLASS_AGES)}
        self.num_classes = len(deer_vit.CLASS_AGES)
        self.input_size = (deer_vit.SIZE, deer_vit.SIZE)
        print(f"Loaded {model_name} ViT successfully")

    def _decode(self, image_data):
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        image_array = np.frombuffer(base64.b64decode(image_data), np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image")
        return img  # BGR, as deer_vit expects

    def analyze_image(self, image_data, include_heatmap=False):
        try:
            img = self._decode(image_data)
            result = deer_vit.predict(self.model, img)

            heatmap_base64 = None
            if include_heatmap:
                try:
                    cam, rgb = deer_vit.heatmap(self.model, img)
                    overlay = self.create_processed_heatmap_overlay(rgb, cam)
                    buffer = io.BytesIO()
                    Image.fromarray(overlay).save(buffer, format='PNG')
                    heatmap_base64 = base64.b64encode(buffer.getvalue()).decode()
                except Exception as e:
                    print(f"Heatmap error: {e}")
                    traceback.print_exc()

            return {
                'success': True,
                'age': float(result['age']),
                'confidence': float(result['confidence']),
                'heatmap_base64': heatmap_base64,
                'all_probabilities': result['all_probabilities']
            }

        except Exception as e:
            print(f"Analysis error: {e}")
            traceback.print_exc()
            return {'success': False, 'error': str(e)}


jawbone_analyzer = None
trailcam_analyzer = None

# Which trail-camera model to serve: "vit" (new) or "b5" (previous model, kept
# for rollback: set TRAILCAM_MODEL=b5 and redeploy, no code change needed).
TRAILCAM_MODEL = os.environ.get('TRAILCAM_MODEL', 'vit').lower()
MODEL_DIR = os.environ.get('MODEL_DIR', '/app')
# Direct-download Dropbox link to vit_base_dinov3_full_s42_fp16.pth (file kept in
# deer-age-api/ on Dropbox). TRAILCAM_VIT_URL overrides it.
VIT_URL = os.environ.get('TRAILCAM_VIT_URL', 'https://www.dropbox.com/scl/fi/fw24w7wg8cri84luh3t68/vit_base_dinov3_full_s42_fp16.pth?rlkey=ooxkvqu203l3lk0nasi129af4&dl=1')


def download_model(model_type):
    if model_type == 'jawbone':
        MODEL_URL = "https://www.dropbox.com/scl/fi/ziq8fbcx7l8jlk3ea5ofd/jawbone_ensemble.pth?rlkey=y7e51qh7xdvfj5k05x6ml4xzw&st=ndzw14qe&dl=1"
        local_path = os.path.join(MODEL_DIR, "jawbone_ensemble.pth")
    elif TRAILCAM_MODEL == 'vit':
        MODEL_URL = VIT_URL
        local_path = os.path.join(MODEL_DIR, "vit_base_dinov3_full_s42_fp16.pth")
    else:
        MODEL_URL = "https://www.dropbox.com/scl/fi/9parnlqr3zgl7blr39vwc/251809_enb5.pth?rlkey=tdktdgobsloihf975fzprljs6&dl=1"
        local_path = os.path.join(MODEL_DIR, "251809_enb5.pth")

    if os.path.exists(local_path) and os.path.getsize(local_path) > 1000000:
        return local_path

    print(f"Downloading {model_type} model...")
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, local_path)
    return local_path


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'jawbone_loaded': jawbone_analyzer is not None,
        'trailcam_loaded': trailcam_analyzer is not None
    })


@app.route('/debug_files', methods=['GET'])
def list_debug_files():
    files = glob.glob('/tmp/*.png')
    file_list = [os.path.basename(f) for f in files]
    return jsonify({'files': file_list})


@app.route('/debug_file/<filename>', methods=['GET'])
def get_debug_file(filename):
    filepath = f'/tmp/{filename}'
    if os.path.exists(filepath):
        return send_file(filepath, mimetype='image/png')
    else:
        return jsonify({'error': 'File not found'}), 404


@app.route('/analyze', methods=['POST'])
def analyze_endpoint():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'success': False, 'error': 'No image data provided'}), 400

        model_type = data.get('model_type', 'jawbone')
        include_heatmap = data.get('include_heatmap', False)

        if model_type == 'jawbone':
            analyzer = jawbone_analyzer
        elif model_type == 'trailcam':
            analyzer = trailcam_analyzer
        else:
            return jsonify({'success': False, 'error': f'Unknown model type: {model_type}'}), 400

        if analyzer is None:
            return jsonify({'success': False, 'error': f'{model_type} model not loaded'}), 500

        result = analyzer.analyze_image(data['image'], include_heatmap)
        return jsonify(result)

    except Exception as e:
        print(f"Endpoint error: {e}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': 'Internal server error'}), 500


@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message': 'Deer Age Analysis API',
        'status': 'running',
        'models': {
            'jawbone': "Loaded" if jawbone_analyzer else "Not loaded",
            'trailcam': "Loaded" if trailcam_analyzer else "Not loaded"
        }
    })


def init_models():
    global jawbone_analyzer, trailcam_analyzer

    try:
        print("Initializing models...")

        jawbone_path = download_model('jawbone')
        if jawbone_path:
            jawbone_analyzer = DeerAnalyzer(jawbone_path, 'jawbone')
            print("Jawbone model loaded!")

        trailcam_path = download_model('trailcam')
        if trailcam_path:
            analyzer_cls = ViTAnalyzer if TRAILCAM_MODEL == 'vit' else SingleModelAnalyzer
            trailcam_analyzer = analyzer_cls(trailcam_path, 'trailcam')
            print(f"Trail camera model loaded! ({TRAILCAM_MODEL})")

        print("Models ready!")
        return True

    except Exception as e:
        print(f"Failed to initialize models: {e}")
        traceback.print_exc()
        return False


print("Starting API...")
init_models()
print("API ready!")

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)

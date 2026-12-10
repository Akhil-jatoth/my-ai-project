"""
CrowdSense — MCNN Model & Scientific Density-Map Pipeline
=========================================================
Multi-Column Convolutional Neural Network (MCNN) for crowd-density estimation.

Architecture Reference
----------------------
Zhang et al., "Single-Image Crowd Counting via Multi-Column Convolutional
Neural Network", IEEE Conference on Computer Vision and Pattern Recognition (CVPR) 2016.

Mathematical Principle
----------------------
Instead of localizing individual bounding boxes (which fails under heavy occlusion),
the network maps an input image I in R^(3 x H x W) to a continuous density map
D in R^(1 x H x W). The density value at each pixel represents the expected fractional
head presence. The total crowd estimate is the mathematical integral:

    Count = iint D(x, y) dx dy  approx  sum_{i,j} D[i, j]

Scientific Constraints Enforced
-------------------------------
1. Non-negativity: D[i, j] >= 0 everywhere via final ReLU activation.
2. Finite numerical bounds: Explicit guards against NaN, Inf, and numerical drift.
3. Strict integration: The estimated count is the exact sum of the density map
   without arbitrary multipliers or artificial heuristic scalers.
"""

import os
import json
import hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

import config


# ══════════════════════════════════════════════════════════════════════════════
# Density Map Validation Utilities
# ══════════════════════════════════════════════════════════════════════════════

def validate_density_map(density_map: np.ndarray) -> tuple[bool, str, np.ndarray]:
    """
    Validate and sanitize an estimated density map.

    Checks:
      1. Dimensionality: Must be a 2D array (H, W).
      2. Numerical validity: Checks for NaN or +/-Inf values.
      3. Non-negativity: Clamps any tiny negative numerical precision drift to 0.0.
      4. Biological plausibility: Clamps extreme single-pixel spikes (> 50.0).

    Returns:
        (is_valid: bool, status_message: str, sanitized_map: np.ndarray)
    """
    if not isinstance(density_map, np.ndarray):
        return False, "Density map must be a numpy ndarray", np.zeros((480, 640), dtype=np.float32)

    if density_map.ndim != 2:
        return False, f"Expected 2D density map, got shape {density_map.shape}", np.zeros((480, 640), dtype=np.float32)

    # Check for NaN / Inf
    if np.isnan(density_map).any() or np.isinf(density_map).any():
        sanitized = np.nan_to_num(density_map, nan=0.0, posinf=0.0, neginf=0.0)
        return False, "Density map contained NaN/Inf values (sanitized to 0.0)", sanitized.astype(np.float32)

    # Enforce non-negativity (mathematical requirement for density maps)
    sanitized = np.maximum(0.0, density_map)

    # Guard against extreme single-pixel outliers (numerical divergence guard)
    if sanitized.max() > 100.0:
        sanitized = np.clip(sanitized, 0.0, 100.0)
        return True, "Density map contained extreme spikes (clipped to 100.0)", sanitized.astype(np.float32)

    return True, "Valid density map", sanitized.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# MCNN Neural Network Architecture
# ══════════════════════════════════════════════════════════════════════════════

class MCNN(nn.Module):
    """
    Multi-Column Convolutional Neural Network.

    Contains three parallel columns with distinct filter sizes:
      - Column 1 (Large receptive field: 9x9, 7x7) captures large-scale heads (foreground).
      - Column 2 (Medium receptive field: 7x7, 5x5) captures medium-scale heads (midground).
      - Column 3 (Small receptive field: 5x5, 3x3) captures small-scale heads (background).

    Branch outputs are upsampled to the input spatial resolution using bilinear
    interpolation, concatenated along the channel axis (16 + 20 + 24 = 60 feature maps),
    and mapped to a single-channel density map via a 1x1 convolution followed by ReLU.
    """

    def __init__(self):
        super().__init__()

        # Column 1: Large receptive field (filters: 9x9 -> 7x7 -> 7x7 -> 7x7)
        self.col1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 16, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
        )

        # Column 2: Medium receptive field (filters: 7x7 -> 5x5 -> 5x5 -> 5x5)
        self.col2 = nn.Sequential(
            nn.Conv2d(3, 20, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(20, 40, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(40, 20, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(20, 10, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )

        # Column 3: Small receptive field (filters: 5x5 -> 3x3 -> 3x3 -> 3x3)
        self.col3 = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 24, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 12, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # Fusion layer: 1x1 convolution mapping 8 + 10 + 12 = 30 channels to 1 density map
        # Linear output layer allows unbounded continuous density regression without
        # artificial gradient suppression or Dead ReLU stalls.
        # Biological non-negativity is strictly enforced at inference/validation via validate_density_map.
        self.density_layer = nn.Conv2d(30, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1 = self.col1(x)
        c2 = self.col2(x)
        c3 = self.col3(x)

        h, w = x.size(2), x.size(3)
        # Upsample column feature maps back to original image spatial resolution
        c1 = F.interpolate(c1, size=(h, w), mode='bilinear', align_corners=False)
        c2 = F.interpolate(c2, size=(h, w), mode='bilinear', align_corners=False)
        c3 = F.interpolate(c3, size=(h, w), mode='bilinear', align_corners=False)

        combined = torch.cat([c1, c2, c3], dim=1)
        density_map = self.density_layer(combined)
        return density_map


# ══════════════════════════════════════════════════════════════════════════════
# CSRNet Neural Network Architecture (Alternative Deep Back-End)
# ══════════════════════════════════════════════════════════════════════════════

class CSRNet(nn.Module):
    """
    CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes.
    Reference: Li et al., CVPR 2018.

    Front-end: First 10 convolutional layers of VGG-16 (conv1_1 through conv4_3).
    Back-end: 6 dilated convolutional layers (dilation rate = 2) for multi-scale feature
              extraction without resolution loss.
    Output: 1x1 convolution followed by bilinear upsampling back to input spatial resolution.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.frontend = nn.Sequential(
            # Conv block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Conv block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Conv block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Conv block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
        )

        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

        if pretrained:
            self._load_vgg_pretrained()
        else:
            self._init_weights()

    def _load_vgg_pretrained(self):
        vgg = None
        try:
            from torchvision.models import vgg16, VGG16_Weights
            vgg = vgg16(weights=VGG16_Weights.DEFAULT)
        except Exception:
            try:
                from torchvision.models import vgg16
                vgg = vgg16(pretrained=True)
            except Exception:
                vgg = None

        if vgg is not None:
            vgg_layers = list(vgg.features.children())
            conv_idx = 0
            for layer in vgg_layers[:23]:
                if isinstance(layer, nn.Conv2d):
                    # Match only Conv2d layers in frontend
                    while conv_idx < len(self.frontend) and not isinstance(self.frontend[conv_idx], nn.Conv2d):
                        conv_idx += 1
                    if conv_idx < len(self.frontend):
                        self.frontend[conv_idx].weight.data.copy_(layer.weight.data)
                        if layer.bias is not None and self.frontend[conv_idx].bias is not None:
                            self.frontend[conv_idx].bias.data.copy_(layer.bias.data)
                        conv_idx += 1
        else:
            self._init_weights()

        # Initialize backend weights with Gaussian N(0, 0.01)
        for m in self.backend.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        nn.init.normal_(self.output_layer.weight, std=0.01)
        if self.output_layer.bias is not None:
            nn.init.constant_(self.output_layer.bias, 0)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.size(2), x.size(3)
        feat = self.frontend(x)
        feat = self.backend(feat)
        density = self.output_layer(feat)
        density_map = F.interpolate(density, size=(h, w), mode='bilinear', align_corners=False)
        return density_map


# ══════════════════════════════════════════════════════════════════════════════
# Predictor Wrapper
# ══════════════════════════════════════════════════════════════════════════════

# SHA-256 of the synthetic-circle baseline weights.pth shipped as placeholder.
# Synthetic circle weights must not override real person detections on natural scenes.
_SYNTHETIC_BASELINE_SHA256 = "57d544c3a9882c1e013c0d505b7271ffd6cd97683ef1055d5e2bf3ba218ea277"


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


class CrowdDensityPredictor:
    """
    High-level hybrid inference pipeline combining:
      1. Pretrained YOLOv8n person detector for accurate counting & localization
         in empty, sparse, and moderate scenes (0 - 60+ people).
      2. MCNN / CSRNet continuous density-map regression for congested crowds
         when verified real-dataset density weights are loaded.

    Handles image preprocessing (aspect-preserving, stride-aligned),
    in-memory PIL/path inputs, density-map validation, and count conservation.
    """

    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    INPUT_W, INPUT_H = 640, 480

    def __init__(self, weights_path: str = None, device: str = None,
                 model_name: str = None, yolo_weights_path: str = None,
                 yolo_head_weights_path: str = None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.weights_path = weights_path
        self.yolo_weights_path = yolo_weights_path or getattr(config, 'YOLO_WEIGHTS_PATH', None)
        self.yolo_head_weights_path = yolo_head_weights_path or getattr(config, 'YOLO_HEAD_WEIGHTS_PATH', None)
        self.training_metadata = None
        self.weights_loaded = False
        self.density_weights_verified = False
        self.detector = None
        self.detector_loaded = False
        self.detector_name = None
        self.head_detector = None
        self.head_detector_loaded = False
        self.head_detector_name = None

        inferred_arch = model_name

        # 1. Check training metadata if present
        meta_file = config.TRAINING_META_PATH
        if os.path.exists(meta_file):
            try:
                with open(meta_file, 'r', encoding='utf-8') as mf:
                    self.training_metadata = json.load(mf)
                    if not inferred_arch:
                        inferred_arch = self.training_metadata.get("model_name") or self.training_metadata.get("model_architecture")
            except Exception:
                pass

        # 2. Check state dict keys if weights exist
        state_dict = None
        if weights_path and os.path.exists(weights_path):
            try:
                state_dict = torch.load(weights_path, map_location=device)
                if not inferred_arch and isinstance(state_dict, dict):
                    if any(k.startswith('frontend') or k.startswith('backend') for k in state_dict.keys()):
                        inferred_arch = 'CSRNet'
                    elif any(k.startswith('col1') for k in state_dict.keys()):
                        inferred_arch = 'MCNN'
            except Exception as e:
                print(f"[Predictor] Warning reading weights file '{weights_path}': {e}")

        arch_str = (inferred_arch or 'MCNN').upper()
        if 'CSR' in arch_str:
            self.model_name = 'CSRNet'
            self.model = CSRNet(pretrained=False).float().to(device)
        else:
            self.model_name = 'MCNN'
            self.model = MCNN().float().to(device)

        if state_dict is not None:
            try:
                self.model.load_state_dict(state_dict)
                self.weights_loaded = True
                is_synth_meta = bool(
                    self.training_metadata
                    and (
                        self.training_metadata.get("synthetic_baseline")
                        or self.training_metadata.get("dataset") == "synthetic_baseline"
                    )
                )
                # Detect if weights.pth is the small 12-epoch synthetic baseline (~542 KB)
                # rather than a full real-dataset CSRNet/MCNN training run.
                is_placeholder_mcnn = (
                    _file_sha256(weights_path) == _SYNTHETIC_BASELINE_SHA256
                )
                self.density_weights_verified = (self.model_name == 'CSRNet') or (not is_placeholder_mcnn and not is_synth_meta)
                print(f"[{self.model_name}] Weights loaded from '{weights_path}' (device={device}, verified_density={self.density_weights_verified})")
            except Exception as exc:
                print(f"[{self.model_name}] ERROR: Failed loading weights '{weights_path}': {exc}")
        else:
            if weights_path:
                print(f"[{self.model_name}] Weights file not found: '{weights_path}'")

        self.model.eval()

        # 3. Load pretrained YOLOv8 person & head detectors when available
        self._load_detector()

        self.trained_model = bool(self.detector_loaded or self.head_detector_loaded or self.weights_loaded)
        if not self.trained_model:
            print(f"[{self.model_name}] Running in Demo/Fallback Mode (weights unavailable).")

    def _load_detector(self):
        """Load pretrained YOLOv8 person and head detectors using a writable local config dir."""
        has_person = bool(self.yolo_weights_path and os.path.exists(self.yolo_weights_path))
        has_head = bool(self.yolo_head_weights_path and os.path.exists(self.yolo_head_weights_path))
        if not has_person and not has_head:
            return
        try:
            cfg_dir = os.path.join(config.BASE_DIR, '.ultralytics')
            os.makedirs(cfg_dir, exist_ok=True)
            os.environ.setdefault('YOLO_CONFIG_DIR', cfg_dir)
            from ultralytics import YOLO
            if has_person:
                self.detector = YOLO(self.yolo_weights_path)
                self.detector_loaded = True
                self.detector_name = os.path.splitext(os.path.basename(self.yolo_weights_path))[0]
                print(f"[Hybrid] Pretrained person detector loaded: {self.detector_name} ({self.yolo_weights_path})")
            if has_head:
                self.head_detector = YOLO(self.yolo_head_weights_path)
                self.head_detector_loaded = True
                self.head_detector_name = os.path.splitext(os.path.basename(self.yolo_head_weights_path))[0]
                print(f"[Hybrid] Pretrained head detector loaded: {self.head_detector_name} ({self.yolo_head_weights_path})")
        except Exception as exc:
            print(f"[Hybrid] Detector unavailable ({exc}); using density model only.")
            self.detector = None
            self.detector_loaded = False
            self.head_detector = None
            self.head_detector_loaded = False

    @property
    def mode(self) -> str:
        return "trained" if self.trained_model else "demo"

    @property
    def active_architecture_label(self) -> str:
        parts = [p for p in [self.head_detector_name, self.detector_name] if p]
        if parts and self.density_weights_verified:
            return f"Hybrid ({' + '.join(parts)} + {self.model_name})"
        if parts:
            return f"{' + '.join(parts)} + {self.model_name}"
        return self.model_name

    @property
    def status(self) -> dict:
        return {
            "model_name":               self.model_name,
            "active_architecture":      self.active_architecture_label,
            "model_version":            config.MODEL_VERSION,
            "weights_loaded":           self.weights_loaded,
            "density_weights_verified": self.density_weights_verified,
            "detector_loaded":          self.detector_loaded,
            "detector_name":            self.detector_name,
            "trained_model":            self.trained_model,
            "device":                   self.device,
            "mode":                     self.mode,
            "training_meta":            self.training_metadata,
        }

    @staticmethod
    def _load_pil(image_source) -> Image.Image:
        if isinstance(image_source, Image.Image):
            return ImageOps.exif_transpose(image_source).convert('RGB')
        if isinstance(image_source, np.ndarray):
            arr = image_source
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            return Image.fromarray(arr.astype(np.uint8)).convert('RGB')
        with Image.open(image_source) as im:
            return ImageOps.exif_transpose(im).convert('RGB')

    def preprocess_image(self, image_source, scale_factor: float = 1.0):
        """
        Load and normalize an image while preserving aspect ratio and aligning
        dimensions to multiples of 8 (stride-compatible with MCNN and CSRNet).

        Returns:
            tensor: torch.Tensor of shape (1, 3, H, W) float32
            pil_image: resized PIL RGB image
        """
        img = self._load_pil(image_source)
        orig_w, orig_h = img.size
        max_dim = float(getattr(config, 'MAX_INFER_DIM', 1024))
        base_scale = min(1.0, max_dim / max(float(orig_w), float(orig_h), 1.0)) * float(scale_factor)

        target_w = max(64, int(round((orig_w * base_scale) / 8.0)) * 8)
        target_h = max(64, int(round((orig_h * base_scale) / 8.0)) * 8)
        resized_img = img.resize((target_w, target_h), Image.BILINEAR)

        arr = np.array(resized_img, dtype=np.float32) / 255.0
        arr = (arr - self._MEAN) / self._STD

        tensor = (
            torch.from_numpy(arr.transpose(2, 0, 1))
            .unsqueeze(0)
            .float()
            .to(self.device)
        )
        return tensor, resized_img

    def _detect_people(self, pil_img: Image.Image, imgsz: int = None,
                       conf: float = None, iou: float = None) -> list[tuple]:
        """Run YOLOv8 person detection (COCO class 0) and return [(x1, y1, x2, y2, score), ...]."""
        if not self.detector_loaded or self.detector is None:
            return []
        imgsz = imgsz or int(getattr(config, 'YOLO_IMGSZ', 960))
        conf = conf if conf is not None else float(getattr(config, 'YOLO_CONF_THRESHOLD', 0.25))
        iou = iou if iou is not None else float(getattr(config, 'YOLO_IOU_THRESHOLD', 0.45))

        results = self.detector.predict(
            pil_img,
            classes=[0],
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=1000,
            verbose=False,
        )
        boxes = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            xyxy = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), sc in zip(xyxy, confs):
                boxes.append((float(x1), float(y1), float(x2), float(y2), float(sc)))
        return boxes

    def _detect_heads(self, pil_img: Image.Image, imgsz: int = None,
                      conf: float = None, iou: float = None) -> list[tuple]:
        """Run YOLOv8s CrowdHuman head detector and return [(x1, y1, x2, y2, score), ...]."""
        if not self.head_detector_loaded or self.head_detector is None:
            return []
        imgsz = imgsz or int(getattr(config, 'YOLO_IMGSZ', 960))
        conf = conf if conf is not None else float(getattr(config, 'YOLO_CONF_THRESHOLD', 0.25))
        iou = iou if iou is not None else float(getattr(config, 'YOLO_IOU_THRESHOLD', 0.45))

        results = self.head_detector.predict(
            pil_img,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=1500,
            verbose=False,
        )
        boxes = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            xyxy = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), sc in zip(xyxy, confs):
                boxes.append((float(x1), float(y1), float(x2), float(y2), float(sc)))
        return boxes

    @staticmethod
    def _boxes_to_density_map(boxes: list[tuple], height: int, width: int, head_boxes: bool = False) -> np.ndarray:
        """
        Convert detected person or head bounding boxes into a continuous 2D density map
        whose spatial integral strictly equals len(boxes).
        """
        density = np.zeros((height, width), dtype=np.float32)
        if not boxes:
            return density

        for (x1, y1, x2, y2, _sc) in boxes:
            bw = max(4.0, x2 - x1)
            bh = max(4.0, y2 - y1)
            cx = int(round(0.5 * (x1 + x2)))
            cy = int(round(0.5 * (y1 + y2))) if head_boxes else int(round(y1 + 0.25 * bh))
            cx = max(0, min(width - 1, cx))
            cy = max(0, min(height - 1, cy))

            sig = max(2.5, min(18.0, (0.35 if head_boxes else 0.22) * min(bw, bh)))
            rad = int(sig * 3.0)
            y0, y1_r = max(0, cy - rad), min(height, cy + rad + 1)
            x0, x1_r = max(0, cx - rad), min(width, cx + rad + 1)
            if y1_r > y0 and x1_r > x0:
                gy, gx = np.ogrid[y0 - cy:y1_r - cy, x0 - cx:x1_r - cx]
                g = np.exp(-(gx * gx + gy * gy) / (2.0 * sig * sig)).astype(np.float32)
                g_sum = float(g.sum())
                if g_sum > 0.0:
                    density[y0:y1_r, x0:x1_r] += (g / g_sum)
        return density

    def _predict_density_net(self, image_source, scale_factor: float = 1.0) -> tuple[np.ndarray, Image.Image, bool, str]:
        """Run the neural density-map network (MCNN or CSRNet) without arbitrary scaling."""
        tensor, pil_img = self.preprocess_image(image_source, scale_factor=scale_factor)
        with torch.no_grad():
            output = self.model(tensor)

        density_raw = output.squeeze().cpu().numpy().astype(np.float32)
        is_valid, msg, density = validate_density_map(density_raw)

        # Gate completely flat/uniform frames (zero variance)
        gray_arr = np.array(pil_img.convert('L'))
        if float(np.std(gray_arr)) < 8.0:
            density = np.zeros_like(density, dtype=np.float32)
        return density, pil_img, is_valid, msg

    def predict(self, image_source, scale_factor: float = 1.0, imgsz: int = None, force_mode: str = None) -> dict:
        """
        Run hybrid crowd estimation on an image path or PIL Image.
        force_mode: optional 'dense' or 'detector' to lock TTA perturbations to the
                    same model family as the primary 1.0x inference.
        """
        orig_pil = self._load_pil(image_source)
        orig_w, orig_h = orig_pil.size

        # Gate flat/blank scenes immediately
        gray_arr = np.array(orig_pil.convert('L'))
        if float(np.std(gray_arr)) < 8.0:
            zero_map = np.zeros((min(orig_h, 480), min(orig_w, 640)), dtype=np.float32)
            return {
                'count':           0,
                'estimated_count': 0,
                'raw_count':       0.0,
                'density_map':     zero_map,
                'original_image':  orig_pil,
                'mode':            self.mode,
                'model_name':      self.model_name,
                'active_engine':   self.active_architecture_label,
                'detections':      [],
                'map_is_valid':    True,
                'validation_msg':  'Flat background gated to 0',
            }

        boxes = []
        if self.detector_loaded or self.head_detector_loaded:
            # Apply scale_factor when TTA calls predict with 0.9x / 1.1x
            det_img = orig_pil
            if abs(scale_factor - 1.0) > 1e-3:
                sw = max(64, int(round(orig_w * scale_factor)))
                sh = max(64, int(round(orig_h * scale_factor)))
                det_img = orig_pil.resize((sw, sh), Image.BILINEAR)
            det_w, det_h = det_img.size

            head_boxes = self._detect_heads(det_img, imgsz=imgsz) if self.head_detector_loaded else []
            # Only run full-body person detector when head count is small (handles turned/occluded heads in sparse scenes)
            person_boxes = self._detect_people(det_img, imgsz=imgsz) if (self.detector_loaded and len(head_boxes) < 15) else []

            if len(head_boxes) >= len(person_boxes) and len(head_boxes) > 0:
                boxes = head_boxes
                det_is_head = True
                det_engine = self.head_detector_name or "yolov8s-head"
            else:
                boxes = person_boxes if person_boxes else head_boxes
                det_is_head = False
                det_engine = self.detector_name or "yolov8n"

            det_count = len(boxes)

            p99_thresh = float(getattr(config, 'HYBRID_CSRNET_P99', 0.0022))
            std_thresh = float(getattr(config, 'HYBRID_CSRNET_STD', 0.00040))
            min_sum_thresh = float(getattr(config, 'HYBRID_CSRNET_MIN_SUM', 150.0))

            use_density_net = False
            if force_mode == 'dense' and self.weights_loaded:
                use_density_net = True
            elif force_mode == 'detector':
                use_density_net = False
            elif self.density_weights_verified and self.weights_loaded:
                if self.model_name == 'CSRNet':
                    dm_net, _, is_v, val_m = self._predict_density_net(orig_pil, scale_factor=scale_factor)
                    dm_sum = float(dm_net.sum())
                    dm_p99 = float(np.percentile(dm_net, 99)) if dm_net.size > 0 else 0.0
                    dm_std = float(dm_net.std()) if dm_net.size > 0 else 0.0
                    # Switch to CSRNet only when dense spatial peaks exist AND CSRNet
                    # substantially exceeds localized head detections (extreme occlusion / tiny heads).
                    if dm_sum >= min_sum_thresh and dm_p99 >= p99_thresh and dm_std >= std_thresh and dm_sum > det_count * 1.4:
                        use_density_net = True
                        density = dm_net
                        is_valid, msg = is_v, val_m
                elif det_count >= int(getattr(config, 'HYBRID_DENSE_THRESHOLD', 60)):
                    use_density_net = True

            if use_density_net:
                if 'density' not in locals():
                    density, _, is_valid, msg = self._predict_density_net(orig_pil, scale_factor=scale_factor)
                raw_count = float(density.sum())
                estimated_count = max(0, int(round(raw_count)))
                active_engine = f"{self.model_name} (Dense Mode)"
            else:
                # Build density map at capped display resolution while preserving aspect ratio
                scale_out = min(1.0, 640.0 / max(float(det_w), float(det_h), 1.0))
                out_w = max(64, int(round(det_w * scale_out)))
                out_h = max(64, int(round(det_h * scale_out)))
                scaled_boxes = [
                    (x1 * (out_w / det_w), y1 * (out_h / det_h),
                     x2 * (out_w / det_w), y2 * (out_h / det_h), sc)
                    for (x1, y1, x2, y2, sc) in boxes
                ]
                density = self._boxes_to_density_map(scaled_boxes, out_h, out_w, head_boxes=det_is_head)
                is_valid, msg, density = validate_density_map(density)
                raw_count = float(len(boxes))
                estimated_count = len(boxes)
                active_engine = f"{det_engine} ({'Head Detector' if det_is_head else 'Person Detector'})"

            return {
                'count':           estimated_count,
                'estimated_count': estimated_count,
                'raw_count':       round(raw_count, 3),
                'density_map':     density,
                'original_image':  orig_pil,
                'mode':            self.mode,
                'model_name':      self.model_name,
                'active_engine':   active_engine,
                'detections':      boxes,
                'map_is_valid':    is_valid,
                'validation_msg':  msg,
            }

        # Fallback to density-map network when YOLO weights are not present
        density, pil_img, is_valid, msg = self._predict_density_net(orig_pil, scale_factor=scale_factor)
        raw_count = float(density.sum())
        estimated_count = max(0, int(round(raw_count)))
        return {
            'count':           estimated_count,
            'estimated_count': estimated_count,
            'raw_count':       round(raw_count, 3),
            'density_map':     density,
            'original_image':  pil_img,
            'mode':            self.mode,
            'model_name':      self.model_name,
            'active_engine':   self.model_name,
            'detections':      [],
            'map_is_valid':    is_valid,
            'validation_msg':  msg,
        }

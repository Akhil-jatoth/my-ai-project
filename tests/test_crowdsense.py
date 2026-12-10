"""
=============================================================================
CrowdSense — Comprehensive Test Suite
Validates mathematical correctness, API contracts, image quality diagnostics,
uncertainty estimation, spatial risk zones, capacity calculations, security,
and database persistence.
=============================================================================
"""

import os
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import io
import unittest
import numpy as np
from PIL import Image

try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

import config
import torch
from model.crowd_model import validate_density_map, MCNN, CSRNet, CrowdDensityPredictor
from train import CombinedCountEuclideanLoss, generate_density_map
from app import (
    app,
    generate_cv_fallback_density,
    analyze_image_quality,
    calculate_estimation_reliability,
    calculate_uncertainty,
    classify_density,
    detect_high_density_zones,
    init_db,
    get_db
)

class TestCrowdSenseCore(unittest.TestCase):
    """Phase 1, 2, 7, 8, 9, 10, 11: Scientific validation of mathematical algorithms."""

    def test_density_map_validation_clean(self):
        """Phase 2: Validate clean, non-negative finite density map."""
        clean_map = np.full((64, 64), 0.05, dtype=np.float32)
        valid, msg, sanitized = validate_density_map(clean_map)
        self.assertTrue(valid, f"Clean map should be valid: {msg}")
        self.assertEqual(sanitized.shape, clean_map.shape)

    def test_density_map_validation_nan_inf(self):
        """Phase 2: Validate rejection of NaN and Inf in density maps."""
        nan_map = np.full((32, 32), 0.1, dtype=np.float32)
        nan_map[10, 10] = np.nan
        valid, msg, _ = validate_density_map(nan_map)
        self.assertFalse(valid)
        self.assertIn("NaN", msg)

        inf_map = np.full((32, 32), 0.1, dtype=np.float32)
        inf_map[10, 10] = np.inf
        valid, msg, _ = validate_density_map(inf_map)
        self.assertFalse(valid)
        self.assertIn("NaN/Inf", msg)

    def test_density_map_validation_negative(self):
        """Phase 2: Validate clamping of small negative numerical noise."""
        neg_map = np.full((32, 32), 0.1, dtype=np.float32)
        neg_map[5, 5] = -0.0001
        valid, msg, sanitized = validate_density_map(neg_map)
        self.assertTrue(valid)
        self.assertGreaterEqual(sanitized.min(), 0.0)

    def test_exact_count_integration(self):
        """Phase 1: Verify exact mathematical integration: count = density_map.sum()."""
        density_map = np.zeros((100, 100), dtype=np.float32)
        density_map[20:30, 20:30] = 1.5  # 100 * 1.5 = 150.0
        exact_sum = float(np.sum(density_map))
        self.assertAlmostEqual(exact_sum, 150.0, places=4)
        count_display = int(round(exact_sum))
        self.assertEqual(count_display, 150)

    def test_cv_fallback_deterministic_output(self):
        """Phase 6: Computer Vision fallback produces valid density map with non-negative count."""
        arr = np.zeros((200, 200, 3), dtype=np.uint8)
        for y, x in [(30, 30), (60, 120), (100, 80), (140, 150), (170, 50)]:
            arr[max(0, y-4):min(200, y+5), max(0, x-4):min(200, x+5)] = 255

        dmap, raw_cnt, est_cnt = generate_cv_fallback_density(arr)
        valid, msg, _ = validate_density_map(dmap)
        self.assertTrue(valid, f"CV fallback density map must be valid: {msg}")
        self.assertGreaterEqual(raw_cnt, 0.0)
        self.assertGreaterEqual(est_cnt, 0)

    def test_image_quality_analysis(self):
        """Phase 13: Input quality analysis calculates sharpness, brightness, contrast."""
        sharp_img = np.random.RandomState(42).randint(0, 255, (200, 200, 3), dtype=np.uint8)
        q_sharp = analyze_image_quality(sharp_img)
        self.assertGreater(q_sharp["sharpness"], 50.0)
        self.assertIn("rating", q_sharp)

        flat_img = np.full((200, 200, 3), 128, dtype=np.uint8)
        q_flat = analyze_image_quality(flat_img)
        self.assertLess(q_flat["sharpness"], 10.0)
        self.assertLess(q_flat["contrast"], 5.0)

    def test_estimation_reliability_bounds(self):
        """Phase 7: Estimation Reliability bounded within 25% and 95%."""
        q_good = {"sharpness": 150.0, "contrast": 60.0, "brightness": 128.0, "dimensions": [800, 600]}
        d_map = np.full((50, 50), 0.1, dtype=np.float32)

        rel = calculate_estimation_reliability(d_map, q_good)
        self.assertGreaterEqual(rel, 25)
        self.assertLessEqual(rel, 95)

    def test_uncertainty_interval(self):
        """Phase 8: Uncertainty bounds are symmetric and non-negative."""
        delta, bounds = calculate_uncertainty(count=200, reliability=80, is_trained=False)
        self.assertGreater(delta, 0)
        self.assertEqual(bounds[0], max(0, 200 - delta))
        self.assertEqual(bounds[1], 200 + delta)

    def test_density_classification_thresholds(self):
        """Phase 9: Configurable thresholds determine density level."""
        self.assertEqual(classify_density(20), "Low")
        self.assertEqual(classify_density(100), "Medium")
        self.assertEqual(classify_density(220), "High")
        self.assertEqual(classify_density(450), "Very High")

    def test_spatial_risk_zones_detection(self):
        """Phase 11: Spatial partitioning detects high-density clusters."""
        dmap = np.zeros((100, 100), dtype=np.float32)
        dmap[10:30, 10:30] = 5.0
        zones = detect_high_density_zones(dmap)
        self.assertTrue(len(zones) >= 1)
        self.assertIn("bbox", zones[0])
        self.assertIn("relative_density", zones[0])
        self.assertIn("severity", zones[0])

    def test_csrnet_architecture_and_combined_loss(self):
        """Phase 2: CSRNet forward pass and count-aware auxiliary loss."""
        model = CSRNet(pretrained=False).float()
        dummy_in = torch.randn(1, 3, 128, 128)
        pred = model(dummy_in)
        self.assertEqual(pred.shape, (1, 1, 128, 128))

        criterion = CombinedCountEuclideanLoss(count_weight=0.01)
        target = torch.full((1, 1, 128, 128), 0.05)
        loss = criterion(pred, target)
        self.assertFalse(torch.isnan(loss).any())
        self.assertGreater(float(loss.item()), 0.0)

    def test_predictor_dynamic_arch(self):
        """Phase 2: Predictor dynamically switches between MCNN and CSRNet."""
        pred_mcnn = CrowdDensityPredictor(model_name='MCNN')
        self.assertEqual(pred_mcnn.model_name, 'MCNN')
        self.assertIsInstance(pred_mcnn.model, MCNN)

        pred_csrnet = CrowdDensityPredictor(model_name='CSRNet')
        self.assertEqual(pred_csrnet.model_name, 'CSRNet')
        self.assertIsInstance(pred_csrnet.model, CSRNet)


class TestCrowdSenseAPI(unittest.TestCase):
    """Phase 17, 18, 19, 21: Full Flask integration, security, and persistence tests."""

    @classmethod
    def setUpClass(cls):
        app.config['TESTING'] = True
        cls.client = app.test_client()
        init_db()

    def test_health_endpoint(self):
        """Verify /api/health returns operational status, schema, and validation status."""
        resp = self.client.get('/api/health')
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertTrue(data["status"] == "ok" or data["status"] == "healthy")
        self.assertIn("mode", data)
        self.assertIn("device", data)
        self.assertIn("validation_status", data)
        self.assertIn(data["validation_status"], [
            "MCNN — Trained & Evaluated",
            "MCNN — Trained / Evaluation pending",
            "MCNN — Weights unavailable",
            "CSRNet — Trained & Evaluated",
            "CSRNet — Trained / Evaluation pending",
            "CSRNet — Weights unavailable",
        ])

    def test_model_performance_endpoint_honesty(self):
        """Phase 5: If no evaluation exists, /api/model-performance honestly reports pending."""
        resp = self.client.get('/api/model-performance')
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertIn("evaluated", data)
        if not os.path.exists(config.EVALUATION_METRICS_PATH):
            self.assertFalse(data["evaluated"])
            self.assertIn("not been performed yet", data["message"])

    def test_predict_endpoint_valid_image(self):
        """Phase 18, 20: Predict endpoint returns standardized JSON with timing and diagnostics."""
        img = Image.new('RGB', (160, 120), color=(73, 109, 137))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)

        data = {
            'file': (buf, 'test_synthetic.png'),
            'scene_capacity': '500'
        }
        resp = self.client.post('/api/predict', data=data, content_type='multipart/form-data')
        self.assertEqual(resp.status_code, 200)
        res = json.loads(resp.data)
        self.assertTrue(res["success"])
        self.assertIn("count", res)
        self.assertIn("annotated_image", res)
        self.assertIn("processing_time", res)
        self.assertIn("image_quality", res)
        self.assertIn("uncertainty", res)
        self.assertIn("scene_capacity", res)
        self.assertTrue(res["scene_capacity"]["configured"])
        self.assertEqual(res["scene_capacity"]["capacity"], 500)

    def test_predict_endpoint_unconfigured_capacity(self):
        """Phase 10: When capacity is empty, scene_capacity reports configured=False."""
        img = Image.new('RGB', (120, 120), color=(100, 100, 100))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)

        data = {
            'file': (buf, 'test_uncapacity.png')
        }
        resp = self.client.post('/api/predict', data=data, content_type='multipart/form-data')
        self.assertEqual(resp.status_code, 200)
        res = json.loads(resp.data)
        self.assertFalse(res["scene_capacity"]["configured"])
        self.assertIsNone(res["scene_capacity"].get("occupancy_percent"))

    def test_security_disallowed_extension(self):
        """Phase 21: Security check rejects dangerous file extensions like .exe or .sh."""
        buf = io.BytesIO(b"echo 'malicious payload'")
        data = {'file': (buf, 'exploit.sh')}
        resp = self.client.post('/api/predict', data=data, content_type='multipart/form-data')
        self.assertEqual(resp.status_code, 400)
        res = json.loads(resp.data)
        self.assertFalse(res["success"])
        self.assertIn("Disallowed file extension", res["error"])

    def test_security_corrupted_image(self):
        """Phase 21: Pillow verification catches pseudo-images with corrupted bytes."""
        buf = io.BytesIO(b"PNGFakeHeaderButCorruptDataPayloadBytes1234567890")
        data = {'file': (buf, 'corrupted.png')}
        resp = self.client.post('/api/predict', data=data, content_type='multipart/form-data')
        self.assertEqual(resp.status_code, 400)
        res = json.loads(resp.data)
        self.assertFalse(res["success"])

    def test_history_persistence(self):
        """Phase 22: SQLite database persists records with timestamps and IDs."""
        resp = self.client.get('/api/history')
        self.assertEqual(resp.status_code, 200)
        hist = json.loads(resp.data)
        self.assertIn("history", hist)
        self.assertIsInstance(hist["history"], list)

    def test_zone_count_endpoint(self):
        """Phase 4: Zone counting endpoint integrates density map in sub-region."""
        # 1. First run predict on a synthetic image
        img = Image.new('RGB', (160, 120), color=(80, 80, 80))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        resp = self.client.post('/api/predict', data={'file': (buf, 'test_zone.png')}, content_type='multipart/form-data')
        self.assertEqual(resp.status_code, 200)
        res = json.loads(resp.data)
        self.assertIn("analysis_id", res)
        analysis_id = res["analysis_id"]

        # 2. Query zone-count for half the image [0, 0, 0.5, 1.0]
        zone_payload = {
            "analysis_id": analysis_id,
            "bbox": [0.0, 0.0, 0.5, 1.0]
        }
        zone_resp = self.client.post('/api/zone-count', data=json.dumps(zone_payload), content_type='application/json')
        self.assertEqual(zone_resp.status_code, 200)
        zres = json.loads(zone_resp.data)
        self.assertTrue(zres["success"])
        self.assertIn("zone_count", zres)
        self.assertIn("percentage_of_total", zres)
        self.assertGreaterEqual(zres["zone_count"], 0.0)

    def test_tta_uncertainty_in_predict(self):
        """Phase 4: Real empirical uncertainty is computed via Test-Time Augmentation."""
        img = Image.new('RGB', (160, 120), color=(90, 90, 90))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        resp = self.client.post('/api/predict', data={'file': (buf, 'test_tta.png')}, content_type='multipart/form-data')
        self.assertEqual(resp.status_code, 200)
        res = json.loads(resp.data)
        self.assertIn("uncertainty_tta", res)
        tta = res["uncertainty_tta"]
        self.assertIn("confidence_interval_95", tta)
        self.assertIn("std_dev", tta)
        self.assertIn("mean_count", tta)
        self.assertEqual(tta["variants_evaluated"], 4)

    def test_noise_and_blank_do_not_hallucinate(self):
        """Regression: blank and pure-noise non-crowd images must return 0, not thousands."""
        rng = np.random.RandomState(7)
        noise_arr = rng.randint(40, 210, (240, 320, 3), dtype=np.uint8)
        noise_img = Image.fromarray(noise_arr)
        buf = io.BytesIO()
        noise_img.save(buf, format='PNG')
        buf.seek(0)

        resp = self.client.post('/api/predict', data={'file': (buf, 'noise_test.png')}, content_type='multipart/form-data')
        self.assertEqual(resp.status_code, 200)
        res = json.loads(resp.data)
        self.assertEqual(res["count"], 0)
        self.assertEqual(res["uncertainty"], "±0")

    def test_adaptive_density_map_integral(self):
        """Adaptive k-NN Gaussian density map preserves head count integral."""
        pts = np.array([[50, 50], [55, 60], [60, 52], [120, 140], [125, 148]], dtype=np.float32)
        dmap = generate_density_map((200, 200), pts, adaptive=True)
        self.assertAlmostEqual(float(dmap.sum()), 5.0, delta=0.1)

    def test_predictor_aspect_preserving_and_no_area_ratio_bug(self):
        """Predictor preserves aspect ratio (stride-8 aligned) and avoids 4.6875 scaling distortion."""
        pred = CrowdDensityPredictor(model_name='MCNN')
        wide_img = Image.new('RGB', (800, 400), color=(100, 120, 140))
        tensor, resized = pred.preprocess_image(wide_img, scale_factor=1.0)
        self.assertEqual(tensor.shape[2] % 8, 0)
        self.assertEqual(tensor.shape[3] % 8, 0)
        self.assertAlmostEqual(resized.size[0] / resized.size[1], 2.0, delta=0.05)

    def test_video_predict_endpoint(self):
        """Regression: /api/predict-video processes MP4 clips cleanly without NameError or file locks."""
        import cv2, tempfile
        tmp_vid = os.path.join(tempfile.gettempdir(), 'unit_test_crowd.mp4')
        vw = cv2.VideoWriter(tmp_vid, cv2.VideoWriter_fourcc(*'mp4v'), 5.0, (160, 120))
        frame = np.full((120, 160, 3), 120, dtype=np.uint8)
        for _ in range(6):
            vw.write(frame)
        vw.release()
        try:
            with open(tmp_vid, 'rb') as f:
                resp = self.client.post(
                    '/api/predict-video',
                    data={'file': (f, 'unit_test_crowd.mp4'), 'sample_interval': '1.0'},
                    content_type='multipart/form-data'
                )
            self.assertEqual(resp.status_code, 200)
            res = json.loads(resp.data)
            self.assertTrue(res["success"])
            self.assertGreaterEqual(res["total_frames_sampled"], 1)
        finally:
            if os.path.exists(tmp_vid):
                os.remove(tmp_vid)

if __name__ == '__main__':
    unittest.main()

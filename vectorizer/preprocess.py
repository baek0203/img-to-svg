"""
preprocess.py
입력 이미지 정규화: alpha 분리, 업스케일, 노이즈 제거, Lab 변환
"""
import cv2
import numpy as np
from PIL import Image


def load_image(path_or_bytes) -> tuple[np.ndarray, np.ndarray]:
    """
    이미지 로드 → (rgb H×W×3 uint8, alpha H×W uint8)
    alpha 없으면 모두 255인 마스크 반환
    """
    if isinstance(path_or_bytes, (str, bytes)) and not isinstance(path_or_bytes, bytes):
        img = Image.open(path_or_bytes).convert('RGBA')
    else:
        import io
        img = Image.open(io.BytesIO(path_or_bytes)).convert('RGBA')

    arr = np.array(img)
    rgb   = arr[:, :, :3]
    alpha = arr[:, :,  3]
    return rgb, alpha


def normalize(rgb: np.ndarray, alpha: np.ndarray, upscale: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    정규화 파이프라인:
    1. 업스케일 (선형보간 — anti-alias 최소화)
    2. 아주 약한 blur로 JPEG 압축 노이즈만 제거
    3. Lab 변환 (색상 군집화용)

    반환: (lab H×W×3, rgb_clean H×W×3, alpha_clean H×W)
    """
    h, w = rgb.shape[:2]

    if upscale > 1:
        new_w, new_h = w * upscale, h * upscale
        rgb   = cv2.resize(rgb,   (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # 알파가 반투명인 경계 픽셀 → 흰 배경으로 합성 (이후 분할 안정화)
    alpha_f = (alpha / 255.0)[..., np.newaxis]
    white   = np.ones_like(rgb, dtype=np.float32) * 255
    rgb_flat = (rgb.astype(np.float32) * alpha_f + white * (1 - alpha_f)).astype(np.uint8)

    # 아주 약한 blur (σ=0.7): JPEG 아티팩트만 제거, 경계는 보존
    rgb_clean = cv2.GaussianBlur(rgb_flat, (3, 3), 0.7)

    # Lab 변환
    lab = cv2.cvtColor(rgb_clean, cv2.COLOR_RGB2Lab)

    return lab, rgb_clean, alpha

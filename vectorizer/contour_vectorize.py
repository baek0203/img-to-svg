"""
contour_vectorize.py
blob mask → contour + hierarchy → SVG path (hole 포함)
"""
import cv2
import numpy as np
from typing import List, Tuple
from .bezier_fit import contour_to_path


def mask_to_svg_path(mask: np.ndarray,
                     error_threshold: float = 1.5,
                     dp_epsilon_ratio: float = 0.0002,
                     min_hole_area: int = 10) -> str:
    """
    단일 blob 마스크 → hole을 포함한 SVG path 문자열.

    RETR_CCOMP 로 외곽 + 첫 번째 hole 계층만 추출.
    evenodd fill-rule 과 함께 사용.
    """
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(
        mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if not contours or hierarchy is None:
        return ""

    hier = hierarchy[0]  # (N, 4): next, prev, child, parent
    paths = []

    for idx, cnt in enumerate(contours):
        parent = hier[idx][3]
        is_hole = parent >= 0

        area = cv2.contourArea(cnt)
        if is_hole and area < min_hole_area:
            continue

        # Douglas-Peucker 단순화 (epsilon 작게 → 디테일 보존)
        peri = cv2.arcLength(cnt, True)
        eps = peri * dp_epsilon_ratio
        approx = cv2.approxPolyDP(cnt, eps, True)

        pts = approx.reshape(-1, 2).astype(np.float64)
        if len(pts) < 2:
            continue

        path_str = contour_to_path(pts, error_threshold=error_threshold, closed=True)
        if path_str:
            paths.append(path_str)

    return " ".join(paths)

"""
component_analysis.py
색상별 Connected Components → blob 통계
"""
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List


@dataclass
class Blob:
    label: int          # 색상 클래스 ID
    comp_id: int        # 해당 클래스 내 컴포넌트 ID
    color: np.ndarray   # RGB (3,)
    mask: np.ndarray    # H×W bool
    area: int
    cx: float           # centroid x
    cy: float           # centroid y
    bbox: tuple         # (x, y, w, h)
    circularity: float  # 4π·area / perimeter²
    aspect_ratio: float # w/h


def extract_blobs(label_map: np.ndarray, palette_rgb: np.ndarray,
                  min_area: int = 50) -> List[Blob]:
    """
    각 색상 클래스 마스크에서 connected components를 추출.
    min_area 픽셀 미만인 blob은 무시.
    """
    blobs: List[Blob] = []
    n_classes = len(palette_rgb)

    for cls_id in range(n_classes):
        mask_u8 = (label_map == cls_id).astype(np.uint8) * 255
        n_comp, comp_map, stats, centroids = cv2.connectedComponentsWithStats(
            mask_u8, connectivity=8
        )
        # comp 0은 배경
        for cid in range(1, n_comp):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < min_area:
                continue

            blob_mask = comp_map == cid
            x = int(stats[cid, cv2.CC_STAT_LEFT])
            y = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])

            cx = float(centroids[cid, 0])
            cy = float(centroids[cid, 1])

            # Circularity
            contours, _ = cv2.findContours(
                blob_mask.astype(np.uint8) * 255,
                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            perimeter = sum(cv2.arcLength(c, True) for c in contours)
            circ = (4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0

            aspect = bw / bh if bh > 0 else 1.0

            blobs.append(Blob(
                label=cls_id,
                comp_id=cid,
                color=palette_rgb[cls_id].copy(),
                mask=blob_mask,
                area=area,
                cx=cx, cy=cy,
                bbox=(x, y, bw, bh),
                circularity=float(circ),
                aspect_ratio=float(aspect),
            ))

    # 면적 기준 내림차순
    blobs.sort(key=lambda b: b.area, reverse=True)
    return blobs

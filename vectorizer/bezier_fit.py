"""
bezier_fit.py
contour points → cubic Bézier SVG path
Schneider 곡선 피팅 알고리즘 기반
"""
import numpy as np
from typing import List, Tuple


# ── 퍼블릭 API ───────────────────────────────────────────────────────────────

def _smooth_contour(pts: np.ndarray, sigma: float, closed: bool) -> np.ndarray:
    """
    컨투어 포인트에 Gaussian smoothing 적용.
    픽셀 격자의 계단형(staircase) 노이즈를 제거해 부드러운 곡선 기반을 만든다.
    실제 꺾임(코너)은 sigma가 작으면 보존된다.
    """
    n = len(pts)
    if n < 6 or sigma < 0.1:
        return pts

    radius = max(1, int(sigma * 3))
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * t ** 2 / sigma ** 2)
    kernel /= kernel.sum()

    mode = 'wrap' if closed else 'edge'
    pad = radius

    def smooth1d(arr):
        if closed:
            padded = np.pad(arr, (pad, pad), mode='wrap')
        else:
            padded = np.pad(arr, (pad, pad), mode='edge')
        return np.convolve(padded, kernel, mode='valid')

    return np.column_stack([smooth1d(pts[:, 0]), smooth1d(pts[:, 1])])


def contour_to_path(points: np.ndarray,
                    error_threshold: float = 1.5,
                    closed: bool = True,
                    smooth_sigma: float = 1.2) -> str:
    """
    2D 점 배열 → SVG path 문자열 (M, C, L, Z)

    points: (N, 2) float array
    smooth_sigma: Gaussian smoothing 강도 (0 = 비활성화)
    """
    if len(points) < 2:
        return ""
    pts = points.astype(np.float64)

    # 픽셀 계단 노이즈 제거 (Bezier 피팅 전)
    pts = _smooth_contour(pts, sigma=smooth_sigma, closed=closed)

    # 닫힌 경로면 마지막에 시작점 복사
    if closed and not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0:1]])

    corners = _find_corners(pts, angle_threshold=30.0)
    segments = _split_at_corners(pts, corners, closed=closed)

    cmds = [f"M {pts[0,0]:.2f} {pts[0,1]:.2f}"]
    for seg in segments:
        if len(seg) < 2:
            continue
        # 직선 세그먼트는 L 커맨드 사용 (Bezier 불필요)
        if _is_straight(seg, threshold=0.8):
            cmds.append(f"L {seg[-1,0]:.2f} {seg[-1,1]:.2f}")
        else:
            beziers = _fit_segment_recursive(seg, error_threshold)
            for b in beziers:
                p0, p1, p2, p3 = b
                cmds.append(
                    f"C {p1[0]:.2f} {p1[1]:.2f} {p2[0]:.2f} {p2[1]:.2f} {p3[0]:.2f} {p3[1]:.2f}"
                )
    if closed:
        cmds.append("Z")
    return " ".join(cmds)


# ── 내부 함수들 ──────────────────────────────────────────────────────────────

def _is_straight(pts: np.ndarray, threshold: float = 0.8) -> bool:
    """
    시작~끝 직선으로부터 모든 점의 최대 수직 거리 < threshold 이면 직선으로 판단.
    → L 커맨드 사용, Bezier 피팅 불필요.
    """
    if len(pts) <= 2:
        return True
    p0, p1 = pts[0], pts[-1]
    d = p1 - p0
    length = np.hypot(d[0], d[1])
    if length < 1e-9:
        return True
    normal = np.array([-d[1], d[0]]) / length
    deviations = np.abs((pts - p0) @ normal)
    return float(deviations.max()) < threshold

def _chord_length_param(pts: np.ndarray) -> np.ndarray:
    """호 길이 기반 파라미터 [0, 1]"""
    diffs = np.diff(pts, axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    total = dists.sum()
    if total < 1e-9:
        return np.linspace(0, 1, len(pts))
    t = np.concatenate([[0], np.cumsum(dists) / total])
    return t


def _fit_one_cubic(pts: np.ndarray, t: np.ndarray
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    점 집합에 cubic Bézier 1개를 최소제곱으로 피팅.
    반환: (P0, P1, P2, P3) — 4개 제어점
    """
    P0, P3 = pts[0], pts[-1]
    n = len(pts)

    # Bernstein 기저 계수
    b1 = 3 * t * (1 - t) ** 2   # (n,)
    b2 = 3 * t ** 2 * (1 - t)   # (n,)
    b0 = (1 - t) ** 3
    b3 = t ** 3

    A = np.column_stack([b1, b2])          # (n, 2)
    RHS = pts - np.outer(b0, P0) - np.outer(b3, P3)  # (n, 2)

    ATA = A.T @ A
    if abs(np.linalg.det(ATA)) < 1e-12:
        # Degenerate: straight line
        P1 = P0 + (P3 - P0) / 3
        P2 = P0 + (P3 - P0) * 2 / 3
        return P0, P1, P2, P3

    P1P2 = np.linalg.solve(ATA, A.T @ RHS)  # (2, 2)
    return P0, P1P2[0], P1P2[1], P3


def _bezier_eval(b: tuple, t: np.ndarray) -> np.ndarray:
    P0, P1, P2, P3 = b
    u = 1 - t
    return (np.outer(u**3, P0) + np.outer(3*u**2*t, P1) +
            np.outer(3*u*t**2, P2) + np.outer(t**3, P3))


def _max_error(pts: np.ndarray, t: np.ndarray, b: tuple) -> Tuple[float, int]:
    """피팅 오차 최대값과 그 인덱스"""
    approx = _bezier_eval(b, t)
    errs = np.hypot(*(pts - approx).T)
    idx = int(np.argmax(errs))
    return float(errs[idx]), idx


def _fit_segment_recursive(pts: np.ndarray, threshold: float,
                            depth: int = 0) -> List[tuple]:
    """
    재귀적 Bézier 피팅: 오차가 threshold 초과 시 분할
    """
    if len(pts) < 2:
        return []
    if len(pts) == 2:
        P0, P3 = pts[0], pts[1]
        return [(P0, P0 + (P3-P0)/3, P0 + (P3-P0)*2/3, P3)]

    t = _chord_length_param(pts)
    b = _fit_one_cubic(pts, t)
    max_err, split_idx = _max_error(pts, t, b)

    if max_err <= threshold or depth >= 8 or len(pts) <= 4:
        return [b]

    # 분할
    left  = _fit_segment_recursive(pts[:split_idx + 1], threshold, depth + 1)
    right = _fit_segment_recursive(pts[split_idx:],     threshold, depth + 1)
    return left + right


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_a = np.clip(np.dot(v1/n1, v2/n2), -1, 1)
    return float(np.degrees(np.arccos(cos_a)))


def _find_corners(pts: np.ndarray, angle_threshold: float = 35.0,
                  window: int = 3) -> List[int]:
    """
    연속된 선분 사이 각도가 angle_threshold 이상인 점 → corner
    """
    n = len(pts)
    corners = [0]
    for i in range(window, n - window):
        v1 = pts[i] - pts[i - window]
        v2 = pts[i + window] - pts[i]
        ang = _angle_between(v1, v2)
        if ang > angle_threshold:
            corners.append(i)
    corners.append(n - 1)
    return corners


def _split_at_corners(pts: np.ndarray, corners: List[int],
                       closed: bool) -> List[np.ndarray]:
    """corner 인덱스로 점 집합을 세그먼트로 분할"""
    segments = []
    for i in range(len(corners) - 1):
        seg = pts[corners[i]: corners[i + 1] + 1]
        if len(seg) >= 2:
            segments.append(seg)
    return segments

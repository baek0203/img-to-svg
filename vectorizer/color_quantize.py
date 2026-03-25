"""
color_quantize.py
K-Means 색상 군집화 → 팔레트 정리 → label_map 생성
"""
import numpy as np
import cv2
from sklearn.cluster import KMeans, MiniBatchKMeans


def quantize(lab: np.ndarray, alpha: np.ndarray, n_colors: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """
    Lab 이미지를 n_colors로 군집화.

    반환:
        label_map : H×W int32  (각 픽셀의 색상 클래스)
        palette   : k×3 uint8  (BGR 팔레트, 각 클래스의 대표 RGB 색)
    """
    h, w = lab.shape[:2]
    opaque = alpha > 32  # 반투명 경계 픽셀 제외 (anti-alias 아티팩트 방지)

    # Lab a,b 채널로 색상 분류 (L은 밝기라 덜 중요하지만 포함)
    pixels = lab.reshape(-1, 3).astype(np.float32)
    opaque_flat = opaque.reshape(-1)

    opaque_pixels = pixels[opaque_flat]

    # 픽셀 수가 많으면 MiniBatch로 속도 향상
    if len(opaque_pixels) > 50_000:
        km = MiniBatchKMeans(n_clusters=n_colors, n_init=3, random_state=42, batch_size=4096)
    else:
        km = KMeans(n_clusters=n_colors, n_init=5, random_state=42)

    km.fit(opaque_pixels)

    # 전체 픽셀에 레이블 할당 (투명 픽셀은 -1)
    labels_all = np.full(h * w, -1, dtype=np.int32)
    labels_all[opaque_flat] = km.predict(opaque_pixels).astype(np.int32)
    label_map = labels_all.reshape(h, w)

    # 팔레트: Lab → RGB 변환
    # cluster_centers_는 이미 OpenCV uint8 Lab 스케일 (L∈[0,255], a,b∈[0,255])
    # 그대로 uint8로 clip 후 역변환
    centers_lab = km.cluster_centers_.astype(np.float32)  # k×3
    centers_lab_u8 = np.clip(centers_lab, 0, 255).astype(np.uint8).reshape(1, -1, 3)
    palette_rgb = cv2.cvtColor(centers_lab_u8, cv2.COLOR_Lab2RGB)[0]  # k×3 RGB

    return label_map, palette_rgb


def merge_small_classes(label_map: np.ndarray, palette_rgb: np.ndarray,
                         min_ratio: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """
    전체 불투명 픽셀 대비 min_ratio 미만인 작은 클래스를
    Lab 거리가 가장 가까운 큰 클래스로 병합.
    """
    opaque = label_map >= 0
    total = int(np.count_nonzero(opaque))
    if total == 0:
        return label_map, palette_rgb

    unique, counts = np.unique(label_map[opaque], return_counts=True)
    ratios = counts / total

    small_ids = set(unique[ratios < min_ratio].tolist())
    if not small_ids:
        return label_map, palette_rgb

    lab_palette = _rgb_to_lab_palette(palette_rgb)
    new_map = label_map.copy()

    for sid in small_ids:
        # 가장 가까운 큰 클래스 탐색
        src_lab = lab_palette[sid]
        best_dist, best_id = np.inf, -1
        for tid in unique:
            if tid in small_ids or tid == sid:
                continue
            d = np.linalg.norm(src_lab - lab_palette[tid])
            if d < best_dist:
                best_dist, best_id = d, int(tid)
        if best_id >= 0:
            new_map[new_map == sid] = best_id

    # 팔레트에서 사라진 클래스 제거 후 재번호
    remaining = sorted(set(np.unique(new_map[new_map >= 0]).tolist()))
    remap = {old: new for new, old in enumerate(remaining)}
    final_map = np.full_like(new_map, -1)
    for old, new in remap.items():
        final_map[new_map == old] = new
    final_palette = palette_rgb[remaining]

    return final_map, final_palette


def edge_guided_quantize(rgb: np.ndarray, alpha: np.ndarray,
                         n_colors: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """
    엣지-우선 분할:
    1. Canny 엣지 감지 → 경계선 확정
    2. 경계로 나뉜 영역에 flood-fill → connected components
    3. 영역별 평균 Lab → KMeans → 색상 팔레트
    4. 각 영역에 클러스터 레이블 할당

    KMeans 직접 분류보다 실제 시각 경계에 가깝고 안티앨리어싱에 강함.
    엣지 픽셀(label=-1)은 이후 mode_filter로 채움.
    """
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)

    # ── 1. Multi-channel Canny ────────────────────────────────────────
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # 이미지 전체 밝기 기반 자동 임계값
    opaque_gray = gray[alpha >= 128]
    v = float(np.median(opaque_gray)) if len(opaque_gray) > 0 else 128.0
    lo = max(10, int(v * 0.25))
    hi = min(255, int(v * 0.75))

    edges = cv2.Canny(gray, lo, hi)
    # Lab 각 채널 엣지 추가 (색상 경계 강화)
    for ch in range(3):
        e = cv2.Canny(lab[:, :, ch], lo, hi)
        edges = cv2.bitwise_or(edges, e)

    # 투명 영역 제외
    edges[alpha < 128] = 0

    # ── 2. Flood fill: 비엣지 불투명 픽셀 → connected components ─────
    fill_mask = np.zeros((h, w), dtype=np.uint8)
    fill_mask[(edges == 0) & (alpha >= 128)] = 255
    n_comp, comp_map = cv2.connectedComponents(fill_mask, connectivity=8)
    # comp_map: 0 = 엣지/투명, 1..n_comp-1 = 영역

    # ── 3. 영역별 평균 Lab 색상 계산 ──────────────────────────────────
    min_area = max(8, int(h * w * 0.00004))
    valid_ids: list[int] = []
    avg_labs: list[np.ndarray] = []

    for cid in range(1, n_comp):
        mask = comp_map == cid
        if int(mask.sum()) < min_area:
            continue
        avg_lab = lab[mask].mean(axis=0).astype(np.float32)
        valid_ids.append(cid)
        avg_labs.append(avg_lab)

    if not valid_ids:
        # fallback: 픽셀 단위 KMeans
        return quantize(lab, alpha, n_colors)

    avg_labs_arr = np.array(avg_labs, dtype=np.float32)  # (N, 3)

    # ── 4. KMeans on component average colors ─────────────────────────
    actual_k = min(n_colors, len(valid_ids))

    if actual_k <= 1:
        palette_rgb = _lab_centers_to_rgb(avg_labs_arr[:1])
        lmap = np.full((h, w), -1, dtype=np.int32)
        for cid in valid_ids:
            lmap[comp_map == cid] = 0
        return lmap, palette_rgb

    if len(valid_ids) <= actual_k:
        # 영역 수 ≤ 요청 색상 수: 각 영역이 그대로 클러스터
        comp_labels = np.arange(len(valid_ids), dtype=np.int32)
        centers_lab = avg_labs_arr
    else:
        km = KMeans(n_clusters=actual_k, n_init=5, random_state=42)
        km.fit(avg_labs_arr)
        comp_labels = km.labels_.astype(np.int32)
        centers_lab = km.cluster_centers_.astype(np.float32)

    # ── 5. label_map 구성 ─────────────────────────────────────────────
    lmap = np.full((h, w), -1, dtype=np.int32)
    for i, cid in enumerate(valid_ids):
        lmap[comp_map == cid] = int(comp_labels[i])

    palette_rgb = _lab_centers_to_rgb(centers_lab)
    return lmap, palette_rgb


def _lab_centers_to_rgb(centers_lab: np.ndarray) -> np.ndarray:
    """Lab 클러스터 중심 → RGB uint8 팔레트"""
    u8 = np.clip(centers_lab, 0, 255).astype(np.uint8).reshape(1, -1, 3)
    return cv2.cvtColor(u8, cv2.COLOR_Lab2RGB)[0]


def _rgb_to_lab_palette(palette_rgb: np.ndarray) -> np.ndarray:
    k = len(palette_rgb)
    arr = palette_rgb.reshape(1, k, 3).astype(np.uint8)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2Lab)[0].astype(np.float32)
    return lab

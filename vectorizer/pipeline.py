"""
pipeline.py
간소화된 벡터화 파이프라인

PNG/JPG bytes
  → 전처리 (Lab 변환)
  → 색상 군집화 (KMeans)
  → alpha 마스킹 (반투명 픽셀 완전 배제)
  → Connected Components
  → blob → Bézier path
  → SVG 조립 (면적 큰 순 = 배경 먼저)
"""
import time
import numpy as np
import cv2
from typing import Union

from .preprocess         import load_image, normalize
from .color_quantize     import edge_guided_quantize, merge_small_classes
from .component_analysis import extract_blobs
from .contour_vectorize  import mask_to_svg_path
from .svg_writer         import build_svg, rgb_to_hex


def _mode_filter(label_map: np.ndarray, radius: int = 2) -> np.ndarray:
    """
    각 픽셀을 주변 (radius*2+1)² 이웃의 최다 레이블로 교체.
    → anti-alias 픽셀·JPEG 노이즈·얇은 연결이 자연스럽게 흡수되어
      레이블 경계가 선명해짐 (= 외곽선이 명확해짐).
    """
    n_labels = int(label_map.max()) + 1
    best_count = np.zeros(label_map.shape, dtype=np.float32)
    result = label_map.copy()
    k = 2 * radius + 1
    kernel = np.ones((k, k), dtype=np.float32)

    for lid in range(n_labels):
        mask = (label_map == lid).astype(np.float32)
        count = cv2.filter2D(mask, -1, kernel)
        update = count > best_count
        result[update] = lid
        best_count[update] = count[update]

    # 원래 투명(-1) 영역은 복원
    result[label_map == -1] = -1
    return result


def vectorize(
    image_input: Union[str, bytes],
    num_colors:   int   = 10,
    upscale:      int   = 1,
    bezier_error: float = 0.8,
) -> dict:
    log_lines = []
    t0 = time.time()

    def log(msg):
        log_lines.append(msg)
        print(f"[pipeline] {msg}")

    # ── Phase 1: 전처리 ──────────────────────────────────────────────
    log("Phase 1: 전처리")
    rgb_orig, alpha_orig = load_image(image_input)
    orig_h, orig_w = rgb_orig.shape[:2]
    lab, rgb_clean, alpha = normalize(rgb_orig, alpha_orig, upscale=upscale)
    h, w = lab.shape[:2]
    log(f"  원본: {orig_w}×{orig_h}  →  처리: {w}×{h}")

    # ── Phase 2: 엣지-우선 분할 + 색상 할당 ─────────────────────────
    log(f"Phase 2: 엣지-우선 분할 (n_colors={num_colors})")
    label_map, palette = edge_guided_quantize(rgb_clean, alpha, n_colors=num_colors)
    label_map, palette = merge_small_classes(label_map, palette, min_ratio=0.003)

    # mode filter: 엣지 갭 픽셀(-1)을 인접 색상으로 채우고 경계 정리
    label_map = _mode_filter(label_map, radius=2)

    # 반투명 픽셀 완전 배제 (mode filter 이후 재적용)
    label_map[alpha < 128] = -1

    n_final = len(palette)
    log(f"  최종 팔레트: {n_final}색")

    # ── Phase 3: Connected Components ────────────────────────────────
    log("Phase 3: Connected Components")
    min_area = max(30, int((w * h) * 0.00008))
    blobs = extract_blobs(label_map, palette, min_area=min_area)
    log(f"  blob 수: {len(blobs)}")

    # ── Phase 4: 벡터화 + SVG 조립 ───────────────────────────────────
    # 색상별로 그룹화 → 총 면적 내림차순 (큰 덩어리 = 배경 먼저 렌더링)
    log("Phase 4: 벡터화 + SVG 조립")

    color_groups: dict = {}
    for b in blobs:
        key = tuple(b.color.tolist())
        color_groups.setdefault(key, []).append(b)

    sorted_groups = sorted(
        color_groups.items(),
        key=lambda kv: sum(b.area for b in kv[1]),
        reverse=True,
    )

    layers = []
    objects_meta = []

    for cidx, (ckey, cblobs) in enumerate(sorted_groups):
        paths = []
        for b in cblobs:
            p = mask_to_svg_path(b.mask, error_threshold=bezier_error)
            if p:
                paths.append(p)

        if not paths:
            continue

        color_arr = np.array(ckey, dtype=np.uint8)
        hex_color = rgb_to_hex(color_arr)
        layers.append({
            "id":          f"layer-{cidx}",
            "paths":       paths,
            "color":       color_arr,
            "use_evenodd": True,
        })
        objects_meta.append({
            "id":         f"layer-{cidx}",
            "color":      hex_color,
            "path_count": len(paths),
        })
        log(f"  [layer-{cidx}] 색={hex_color} blobs={len(cblobs)} paths={len(paths)}")

    svg_str = build_svg(layers, orig_w, orig_h, upscale=upscale)
    log(f"  SVG 생성 완료: {len(svg_str):,} bytes")

    elapsed = time.time() - t0
    log(f"완료: {elapsed:.1f}s")

    return {
        "svg":     svg_str,
        "palette": [rgb_to_hex(c) for c in palette],
        "objects": objects_meta,
        "quality": -1.0,
        "log":     "\n".join(log_lines),
    }

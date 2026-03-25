import cv2
import numpy as np
from PIL import Image
import subprocess
import os
import re
import argparse


def smart_vectorize(
    input_path,
    output_path,
    threshold=None,      # None이면 Otsu 자동
    blur_radius=2,
    upscale=4,
    turdsize=10,
    alphamax=1.3,
    opttolerance=0.3,
    invert=False,        # 검은 배경 이미지면 True
    color='#1a1a1a',
    color_mode=False,    # 색상 레이어 분리 모드
    num_colors=8,        # color_mode 팔레트 크기
    drop_background=True # color_mode에서 배경 후보 제거
):
    img = Image.open(input_path).convert('RGBA')
    arr = np.array(img)
    r, g, b, a = arr[:,:,0], arr[:,:,1], arr[:,:,2], arr[:,:,3]
    orig_w, orig_h = img.size
    print(f"[INFO] 원본 크기: {orig_w}x{orig_h}")

    if color_mode:
        return _color_vectorize(
            arr, orig_w, orig_h, output_path,
            upscale, blur_radius, turdsize, alphamax, opttolerance,
            num_colors=num_colors, drop_background=drop_background,
        )

    gray = (r*0.299 + g*0.587 + b*0.114).astype(np.uint8)
    big = cv2.resize(gray, (orig_w*upscale, orig_h*upscale), interpolation=cv2.INTER_LANCZOS4)
    k = blur_radius*upscale*2 + 1
    blurred = cv2.GaussianBlur(big, (k, k), blur_radius*upscale)

    if threshold is None:
        flags = cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU if not invert else cv2.THRESH_BINARY + cv2.THRESH_OTSU
        _, bw = cv2.threshold(blurred, 0, 255, flags)
        print(f"[INFO] Otsu 자동 임계값 적용")
    else:
        flag = cv2.THRESH_BINARY_INV if not invert else cv2.THRESH_BINARY
        _, bw = cv2.threshold(blurred, threshold, 255, flag)
        print(f"[INFO] 임계값: {threshold}")

    k_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (upscale, upscale))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_el)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_el)

    _run_potrace(bw, output_path, orig_w, orig_h, color, turdsize, alphamax, opttolerance)
    print(f"[DONE] {output_path} ({os.path.getsize(output_path)} bytes)")


def _run_potrace(bw, output_path, orig_w, orig_h, color, turdsize, alphamax, opttolerance):
    bmp = '/tmp/_potrace_input.bmp'
    Image.fromarray(bw).convert('1').save(bmp)
    cmd = [
        'potrace', bmp, '-s', '-o', output_path,
        '--color', color,
        '--turdsize', str(turdsize),
        '--alphamax', str(alphamax),
        '--opttolerance', str(opttolerance),
        '-W', f'{orig_w}pt', '-H', f'{orig_h}pt'
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError(
            "potrace 실행 파일을 찾을 수 없습니다. "
            "Ubuntu/WSL에서는 `sudo apt-get install potrace` 후 다시 실행하세요."
        )
    if result.returncode != 0:
        raise RuntimeError(f"potrace 실행 실패: {(result.stderr or '').strip() or 'unknown error'}")


def _watershed_segment(rgb, opaque, ncolors):
    """
    Watershed 알고리즘으로 픽셀 단위 경계를 올바른 색상 영역에 귀속.
    팔레트 양자화만 쓰면 경계 픽셀이 어떤 레이어에도 속하지 않아 틈이 생기는
    문제를 해결한다.
    """
    # 1. MEDIANCUT으로 초기 팔레트 생성 (FASTOCTREE보다 색상 정확도 높음)
    qimg = Image.fromarray(rgb, mode='RGB').quantize(
        colors=ncolors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    q = np.array(qimg, dtype=np.uint8)

    # 2. 경계 픽셀 탐지: 상하좌우 이웃과 팔레트 레이블이 다른 픽셀
    pad = np.pad(q, 1, mode='edge')
    is_boundary = (
        (q != pad[:-2, 1:-1]) |   # 위
        (q != pad[2:,  1:-1]) |   # 아래
        (q != pad[1:-1, :-2]) |   # 왼쪽
        (q != pad[1:-1,  2:])     # 오른쪽
    ) & opaque

    # 3. Watershed markers 구성
    #    - 경계가 아닌 불투명 픽셀: 팔레트 레이블 + 1 (seed)
    #    - 경계 픽셀: 0 (watershed가 채울 미지정 영역)
    #    - 투명 픽셀: -1 (무시)
    markers = np.where(opaque & ~is_boundary, q.astype(np.int32) + 1, 0).astype(np.int32)
    markers[~opaque] = -1

    # 4. Watershed 실행 (BGR 3채널 uint8 이미지 필요)
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.watershed(rgb_bgr, markers)

    # 5. watershed 결과 병합
    #    markers > 0: 레이블+1 (seed 또는 watershed로 채워진 경계)
    #    markers == -1: watershed 경계선 (실제 불연속점) → 원래 q 값 유지
    result = q.copy()
    filled = (markers > 0) & is_boundary & opaque
    result[filled] = (markers[filled] - 1).astype(np.uint8)

    return result, qimg


def _color_vectorize(
    arr,
    orig_w,
    orig_h,
    output_path,
    upscale,
    blur_radius,
    turdsize,
    alphamax,
    opttolerance,
    num_colors=8,
    drop_background=True,
):
    """색상 레이어 분리: Watershed로 픽셀 경계 보정 후 각 색상을 Potrace로 벡터화."""
    alpha = arr[:, :, 3]
    opaque = alpha > 8
    if not np.any(opaque):
        raise RuntimeError("투명 픽셀만 존재하여 색상 벡터화를 수행할 수 없습니다.")

    rgb = arr[:, :, :3]
    opaque_pixels = rgb[opaque]
    unique_count = int(np.unique(opaque_pixels.reshape(-1, 3), axis=0).shape[0])
    ncolors = max(2, min(32, int(num_colors), unique_count))

    # ── 1. Watershed 기반 색상 영역 분리 ────────────────────────────────────
    q, qimg = _watershed_segment(rgb, opaque, ncolors)

    # 팔레트 색상을 원본 픽셀의 중앙값으로 보정 → 양자화 오차 제거
    palette_raw = np.array(qimg.getpalette(), dtype=np.uint8).reshape(-1, 3)
    accurate_palette = {}
    for lid in np.unique(q[opaque]):
        lid = int(lid)
        cluster_mask = (q == lid) & opaque
        if np.any(cluster_mask):
            accurate_palette[lid] = np.median(rgb[cluster_mask], axis=0).astype(np.uint8)
        else:
            accurate_palette[lid] = palette_raw[lid]

    # ── 2. 레이어 필터링 및 배경 제거 ───────────────────────────────────────
    total_opaque = int(np.count_nonzero(opaque))
    min_pixels = max(4, total_opaque // 20000)

    layer_ids = np.unique(q[opaque])
    ordered_layers = sorted(
        layer_ids.tolist(),
        key=lambda lid: int(np.count_nonzero((q == lid) & opaque)),
        reverse=True,
    )

    excluded_layers = set()
    if drop_background and ordered_layers:
        border = np.concatenate([q[0, :], q[-1, :], q[:, 0], q[:, -1]])
        border_ids, border_counts = np.unique(border, return_counts=True)
        border_bg = int(border_ids[np.argmax(border_counts)])

        full_ids, full_counts = np.unique(q[opaque], return_counts=True)
        full_count_map = {int(i): int(c) for i, c in zip(full_ids, full_counts)}
        largest_id = int(full_ids[np.argmax(full_counts)])

        border_ratio = full_count_map.get(border_bg, 0) / max(1, total_opaque)
        largest_ratio = full_count_map.get(largest_id, 0) / max(1, total_opaque)

        # 기존 0.35 → 0.50: 너무 공격적이면 실제 디자인 색상까지 제거됨
        if border_ratio >= 0.50:
            excluded_layers.add(border_bg)
        if largest_ratio >= 0.92:
            excluded_layers.add(largest_id)

    # ── 3. 레이어별 Potrace 벡터화 ──────────────────────────────────────────
    # dilation 커널: watershed 이후에도 남는 경계 틈 1px 보정
    dil_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    global_transform = None  # 모든 레이어가 동일한 transform 사용
    all_layers = []           # (hex_color, [path_strings])

    for layer_id in ordered_layers:
        if int(layer_id) in excluded_layers:
            continue
        mask = ((q == layer_id) & opaque).astype(np.uint8) * 255
        px_count = int(np.count_nonzero(mask))
        if px_count < min_pixels:
            continue

        # 업스케일: INTER_NEAREST로 마스크 경계 보존
        big = cv2.resize(mask, (orig_w * upscale, orig_h * upscale), interpolation=cv2.INTER_NEAREST)
        # 남은 1px 틈 보정
        big = cv2.dilate(big, dil_k, iterations=1)

        # color_mode는 경계가 겹치면 색이 뭉개지므로 최소 블러만
        if blur_radius > 0:
            k = max(3, blur_radius * 2 + 1)
            big = cv2.GaussianBlur(big, (k, k), max(0.4, blur_radius * 0.4))
        _, big = cv2.threshold(big, 127, 255, cv2.THRESH_BINARY)

        color_rgb = accurate_palette[int(layer_id)]
        hex_color = '#{:02x}{:02x}{:02x}'.format(
            int(color_rgb[0]), int(color_rgb[1]), int(color_rgb[2])
        )

        tmp_svg = f'/tmp/_layer_{int(layer_id)}.svg'
        _run_potrace(big, tmp_svg, orig_w, orig_h, hex_color, turdsize, alphamax, opttolerance)

        with open(tmp_svg, encoding='utf-8', errors='replace') as f:
            content = f.read()

        # ── [핵심 버그 수정] transform 추출 ────────────────────────────────
        # 기존 코드: r'<g\b([^>]*)>' — [^>]* 는 개행 문자를 건너뛰지 못함
        # potrace는 <g> 속성을 여러 줄로 출력하므로 transform이 빈 문자열로 추출됨
        # → path 좌표가 업스케일 공간(예: 4000×4000)으로 출력되어 SVG가 완전히 깨짐
        # 수정: re.DOTALL + .*? 로 다중라인 <g> 태그를 올바르게 매칭
        if global_transform is None:
            t_match = re.search(
                r'<g\b.*?transform="([^"]+)"',
                content,
                re.DOTALL | re.IGNORECASE,
            )
            if t_match:
                global_transform = t_match.group(1)

        # 전체 content에서 path 추출 (중첩 <g> 안의 path도 포함)
        paths = re.findall(r'<path\b.*?(?:/>|>[\s\S]*?</path>)', content, re.DOTALL | re.IGNORECASE)
        colored = []
        for p in paths:
            if re.search(r'\bfill=', p, re.IGNORECASE):
                p = re.sub(r'\bfill="[^"]*"', f'fill="{hex_color}"', p, flags=re.IGNORECASE)
            else:
                p = p.replace('<path', f'<path fill="{hex_color}"', 1)
            colored.append(p)

        if colored:
            all_layers.append((hex_color, colored))
            print(f"[INFO] 색상 {hex_color} (px={px_count}) → {len(colored)}개 경로")

    # ── 4. SVG 조립: 단일 <g transform> 래퍼로 좌표계 통일 ─────────────────
    # 기존 코드: 각 path에 개별 transform 속성을 붙였는데 일부 케이스에서 누락됨
    # 수정: 단일 <g transform="...">로 모든 레이어를 묶어 좌표계 일관성 보장
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {orig_w} {orig_h}" '
        f'width="{orig_w}" height="{orig_h}">'
    ]

    if global_transform:
        svg_lines.append(f'  <g transform="{global_transform}">')
        for hex_color, paths in all_layers:
            svg_lines.append(f'    <g fill="{hex_color}" stroke="none">')
            for p in paths:
                # 개별 path의 fill/transform 제거 (상위 g 태그에서 상속)
                p_clean = re.sub(r'\s*(?:fill|transform)="[^"]*"', '', p, flags=re.IGNORECASE)
                svg_lines.append(f'      {p_clean.strip()}')
            svg_lines.append('    </g>')
        svg_lines.append('  </g>')
    else:
        # transform 추출 실패 시 fallback: 원래 paths 그대로
        for hex_color, paths in all_layers:
            svg_lines.append(f'  <g fill="{hex_color}" stroke="none">')
            for p in paths:
                svg_lines.append(f'    {p.strip()}')
            svg_lines.append('  </g>')

    svg_lines.append('</svg>')
    svg = '\n'.join(svg_lines)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(svg)
    print(f"[DONE] {output_path} ({os.path.getsize(output_path)} bytes)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Image to SVG vectorizer (OpenCV + Potrace)')
    parser.add_argument('input', help='입력 이미지 경로')
    parser.add_argument('output', help='출력 SVG 경로')
    parser.add_argument('--threshold', type=int, default=None, help='이진화 임계값 (기본: Otsu 자동)')
    parser.add_argument('--blur', type=int, default=2, help='블러 반경 (기본: 2)')
    parser.add_argument('--upscale', type=int, default=4, help='업스케일 배수 (기본: 4)')
    parser.add_argument('--turdsize', type=int, default=10, help='Potrace 노이즈 제거 크기')
    parser.add_argument('--alphamax', type=float, default=1.3, help='Potrace 곡선 부드러움')
    parser.add_argument('--opttolerance', type=float, default=0.3, help='Potrace 최적화')
    parser.add_argument('--invert', action='store_true', help='검은 배경 이미지')
    parser.add_argument('--color', default='#1a1a1a', help='SVG 색상 (기본: #1a1a1a)')
    parser.add_argument('--color-mode', action='store_true', help='색상 레이어 분리 모드')
    parser.add_argument('--num-colors', type=int, default=8, help='색상 팔레트 개수 (color-mode)')
    parser.add_argument('--keep-background', action='store_true', help='배경 레이어 제거 비활성화')
    args = parser.parse_args()

    smart_vectorize(
        input_path=args.input,
        output_path=args.output,
        threshold=args.threshold,
        blur_radius=args.blur,
        upscale=args.upscale,
        turdsize=args.turdsize,
        alphamax=args.alphamax,
        opttolerance=args.opttolerance,
        invert=args.invert,
        color=args.color,
        color_mode=args.color_mode,
        num_colors=args.num_colors,
        drop_background=(not args.keep_background),
    )

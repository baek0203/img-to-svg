"""
svg_writer.py
그룹 단위 SVG 조립
"""
from typing import List, Dict


def rgb_to_hex(color: np.ndarray) -> str:
    r, g, b = int(color[0]), int(color[1]), int(color[2])
    return f"#{r:02x}{g:02x}{b:02x}"


def build_svg(layers: List[Dict], width: int, height: int,
              upscale: int = 1) -> str:
    """
    layers: [
      {
        "id"      : str,         # 그룹 ID
        "paths"   : [str, ...],  # SVG path d= 문자열 목록
        "color"   : np.ndarray,  # RGB (3,)
        "opacity" : float,       # 기본 1.0
        "use_evenodd": bool,     # hole 있는 경우 True
      }, ...
    ]
    width, height: 원본 크기 (출력 SVG viewport)
    upscale: 전처리에서 업스케일한 배수 → path 좌표를 다시 원본 스케일로 축소
    """
    scale = 1.0 / upscale
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}">'
    ]

    for layer in layers:
        gid     = layer.get("id", "layer")
        color   = layer.get("color", np.array([0, 0, 0]))
        opacity = layer.get("opacity", 1.0)
        even    = layer.get("use_evenodd", False)
        paths   = layer.get("paths", [])

        if not paths:
            continue

        fill_rule = 'fill-rule="evenodd" ' if even else ''
        opacity_attr = f'opacity="{opacity:.2f}" ' if opacity < 1.0 else ''
        hex_color = rgb_to_hex(color)

        parts.append(f'  <g id="{gid}" fill="{hex_color}" {fill_rule}{opacity_attr}stroke="none">')
        for path_d in paths:
            if path_d.strip():
                # upscale 보정: transform으로 전체 그룹 축소
                parts.append(f'    <path d="{path_d}" />')
        parts.append('  </g>')

    # upscale 보정이 필요하면 viewBox를 조정하는 대신 transform 사용
    if upscale > 1:
        inner = "\n".join(parts[1:])
        parts = [
            parts[0],
            f'  <g transform="scale({scale:.6f})">' ,
            inner,
            '  </g>',
        ]

    parts.append('</svg>')
    return "\n".join(parts)

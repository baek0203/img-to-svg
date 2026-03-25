# Vectorizer 재설계 계획

## 핵심 방향 전환

| | 기존 | 신규 |
|---|---|---|
| 접근법 | edge-first | region-first |
| 흐름 | grayscale → threshold → contour | 색상 분할 → 영역 분리 → 객체 분류 → 벡터 재생성 |
| 출력 | 하나의 path (윤곽선 집합) | 의미 단위 그룹 SVG |
| 곡선 | polyline (L 명령) | cubic Bézier (C 명령) |

---

## 폴더 구조

```
files/
├── plan.md
│
├── vectorizer/               ← BE 모듈 패키지
│   ├── __init__.py
│   ├── pipeline.py           ← 메인 오케스트레이터
│   ├── preprocess.py         ← 정규화 (Lab 변환, 노이즈 제거)
│   ├── color_quantize.py     ← K-Means 팔레트 군집화
│   ├── component_analysis.py ← Connected components, blob 통계
│   ├── geometry_detect.py    ← 원형 탐지, 링/이너 분리
│   ├── contour_vectorize.py  ← mask → contour + hierarchy
│   ├── bezier_fit.py         ← contour → cubic Bézier path
│   ├── svg_writer.py         ← 그룹 단위 SVG 조립
│   └── raster_compare.py     ← SVG rasterize → 원본 diff
│
├── fe/
│   └── (정적 HTML/CSS/JS - 현재 web_vectorizer.html)
│
├── web_vectorizer_server.py  ← HTTP 서버 (vectorizer/ import)
└── web_vectorizer.html       ← FE 진입점
```

---

## 파이프라인 상세

### Phase 1 — 전처리 (`preprocess.py`)

```
입력 PNG/JPG
  → RGBA → alpha 분리
  → 2x 업샘플링 (선택)
  → 약한 Gaussian blur (σ=0.5, anti-alias 노이즈만 제거)
  → RGB → Lab 변환
출력: Lab 이미지, alpha mask
```

### Phase 2 — 색상 군집화 (`color_quantize.py`)

```
Lab 이미지
  → K-Means (k=6~12, Lab a,b 축 위주)
  → 대표 팔레트 정리 (면적 작은 클래스 병합)
  → 팔레트 snapping (각 픽셀 → 최근접 대표색 치환)
출력: label_map (H×W, int), palette (k×3, RGB)
```

### Phase 3 — 연결 요소 분리 (`component_analysis.py`)

```
color label_map
  → 색상별 binary mask
  → Connected Components Labeling
  → blob 통계 (area, centroid, bbox, circularity)
출력: blob_list [{label, color, mask, stats}]
```

### Phase 4 — 기하 구조 탐지 (`geometry_detect.py`)

```
blob_list
  → Hough Circle Transform (동심원 탐지)
  → 외곽 링 / 이너 원 분리
  → ring 영역 mask, inner 영역 mask 생성
  → 대칭 분석 (좌우 장식 쌍 탐지)
출력: circles [{cx, cy, r}], region_masks
```

### Phase 5 — 객체 분류 (`geometry_detect.py`)

```
blob_list + region_masks
  → 위치 기반 분류:
      outer_ring   : 링 영역의 큰 색상 blob
      text         : 링 위 소형 분리 blob 집합
      center_symbol: inner 원 내 큰 blob
      decoration   : 링 위 좌우 대칭 소형 blob
출력: classified_objects [{type, blobs}]
```

### Phase 6 — 벡터화 (`contour_vectorize.py` + `bezier_fit.py`)

```
각 객체 mask
  → findContours (RETR_CCOMP: 외곽 + hole 계층 보존)
  → Douglas-Peucker 단순화
  → corner detection (각도 임계값 기반)
  → 구간별 cubic Bézier fitting (Schneider 알고리즘)
  → SVG path string (M, C, Z 명령)
출력: svg_paths [{path_d, fill, fill_rule}]
```

곡선 복원 전략 (객체 유형별):
| 객체 | 방법 |
|---|---|
| 동심원 링 | 원/타원 피팅 → `<circle>` or `<ellipse>` |
| 사자 몸통 | 정밀 Bézier fitting (낮은 error threshold) |
| 글자 | 정밀 Bézier (단순화 금지) |
| 꽃/공 | spline → Bézier |
| shadow | 느슨한 fitting (높은 error threshold) |

### Phase 7 — SVG 조립 (`svg_writer.py`)

```
svg_paths
  → 레이어 순서 결정 (배경 → 링 → 장식 → 중앙)
  → 그룹 단위 <g id="..."> 구성
  → fill-rule="evenodd" (hole 포함 글자/장식)
  → viewBox = 원본 크기
출력: SVG 문자열
```

목표 SVG 구조:
```xml
<svg viewBox="0 0 W H">
  <g id="outer-border">...</g>
  <g id="blue-ring">...</g>
  <g id="text-top">...</g>
  <g id="text-bottom">...</g>
  <g id="inner-white">...</g>
  <g id="lion-shadow">...</g>
  <g id="lion-main">...</g>
  <g id="lion-accent">...</g>
  <g id="decorations">...</g>
</svg>
```

### Phase 8 — 검증 루프 (`raster_compare.py`)

```
SVG → rasterize (cairosvg or svglib)
  → 원본과 픽셀 비교
  → SSIM, IoU 계산
  → 오차 큰 영역 재분할 큐에 추가
출력: quality_score, error_regions
```

---

## MVP 구현 순서

```
MVP 1: 바깥 원 3개 (outer border + blue ring + inner white)
MVP 2: 좌우 장식 (공 2개, 꽃 2개)
MVP 3: 중앙 사자 body vectorization
MVP 4: 텍스트 벡터화
MVP 5: shadow + hole 정교화 + 검증 루프
```

---

## API 계약 (BE ↔ FE)

### POST /api/vectorize
```json
Request:
{
  "image_base64": "...",
  "num_colors": 10,        // 팔레트 크기 (기본 10)
  "upscale": 2,            // 전처리 업스케일 (기본 2)
  "bezier_error": 1.5,     // Bézier fitting 허용 오차 (기본 1.5)
  "validate": false        // rasterize 검증 여부
}

Response:
{
  "svg": "...",
  "palette": ["#1a3a7d", "#c8a020", ...],
  "objects": [
    {"id": "outer-border", "color": "#c8a020", "path_count": 1},
    ...
  ],
  "quality": 0.94,         // SSIM (validate=true 시)
  "log": "..."
}
```

---

## 기술 스택

| 역할 | 라이브러리 |
|---|---|
| 이미지 처리 | OpenCV, PIL |
| 색상 군집화 | sklearn.cluster.KMeans |
| 수치 계산 | NumPy, SciPy |
| SVG 검증 | cairosvg (선택) |
| HTTP 서버 | Python http.server (ThreadingHTTPServer) |
| FE | Vanilla HTML/CSS/JS |

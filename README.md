# Image to SVG Vectorizer

래스터 이미지(PNG/JPG)를 벡터 SVG로 변환하는 파이프라인.
엣지-우선(Edge-guided) 분할 방식으로 anti-aliasing에 강하고 실제 시각 경계를 정확히 추출.

---

## 전체 파이프라인

```
이미지 입력 (PNG/JPG bytes or path)
  ↓
[Phase 1] 전처리
  ↓
[Phase 2] 엣지-우선 분할 + 색상 할당
  ↓
[Phase 3] Connected Components → Blob 추출
  ↓
[Phase 4] 벡터화 + SVG 조립
  ↓
SVG 출력
```

---

## Phase 1: 전처리 (`preprocess.py`)

1. **이미지 로드** — RGBA로 읽어 RGB + alpha 분리
2. **업스케일** — `INTER_LINEAR` 보간 (anti-alias 최소화)
3. **alpha 합성** — 반투명 경계 픽셀을 흰 배경으로 flatten (이후 분할 안정화)
4. **GaussianBlur** (σ=0.7) — JPEG 압축 아티팩트만 제거, 경계선 보존
5. **Lab 변환** — 색상 군집화에 사용할 Lab 이미지 생성

---

## Phase 2: 엣지-우선 분할 (`color_quantize.py` → `edge_guided_quantize`)

기존 KMeans-first 방식은 anti-aliasing으로 경계가 뭉개지는 문제가 있었음.
현재는 **실제 시각 경계를 먼저 확정한 뒤** 색상을 할당하는 방식.

### 2-1. Multi-channel Canny 엣지 감지
- 이미지 밝기(median) 기반으로 자동 임계값 계산 (`lo = v*0.25`, `hi = v*0.75`)
- Grayscale Canny + Lab 3채널 Canny를 OR로 합산 → 색상 경계까지 포착
- 투명 영역 엣지 제거

### 2-2. Flood fill → Connected Components
- 엣지 픽셀과 투명 픽셀을 제외한 나머지를 `connectedComponents`로 영역 분리
- 결과: 각 영역에 고유 ID 부여 (엣지 픽셀은 label=-1)

### 2-3. 영역별 평균 Lab 색상 계산
- 너무 작은 영역(전체의 0.004% 미만) 제외
- 각 영역의 Lab 평균색 계산

### 2-4. KMeans on region averages
- 픽셀 단위가 아닌 **영역 평균색** 기준으로 KMeans 수행 → N개 색상으로 병합
- 각 영역에 클러스터 레이블 할당

### 2-5. 후처리
- **`merge_small_classes`** — 전체 대비 0.3% 미만 소수 클래스를 Lab 거리 가장 가까운 클래스로 흡수
- **`_mode_filter`** (radius=2) — 엣지 갭 픽셀(-1)을 인접 다수 레이블로 채움 + 경계 정리
- 투명 픽셀 재적용 (mode filter 이후 alpha < 128 → label=-1)

---

## Phase 3: Connected Components → Blob 추출 (`component_analysis.py`)

- 각 색상 클래스별로 `connectedComponentsWithStats` 수행
- 면적, centroid, bounding box, circularity, aspect ratio 계산
- `min_area = max(30, 이미지 전체의 0.008%)` 미만 blob 제거
- 결과: `Blob` 객체 리스트 (면적 내림차순 정렬)

---

## Phase 4: 벡터화 + SVG 조립

### 벡터화 (`contour_vectorize.py` + `bezier_fit.py`)

**mask → contour:**
- `cv2.findContours(RETR_CCOMP)` — 외곽선 + hole(내부 구멍) 계층 추출
- Douglas-Peucker 단순화 (epsilon 매우 작게 → 디테일 보존)

**contour → SVG path:**
1. **Gaussian smoothing** (σ=1.2) — 픽셀 격자의 계단형 노이즈 제거
2. **코너 감지** — 연속 선분 사이 각도 30° 이상인 점을 corner로 판별
3. **세그먼트 분할** — corner 기준으로 분할
4. **세그먼트별 피팅:**
   - 직선 세그먼트 (`max deviation < 0.8px`) → `L` 커맨드
   - 곡선 세그먼트 → Schneider 알고리즘 기반 **재귀적 cubic Bézier 피팅** (`C` 커맨드)
     - 오차 > threshold 시 분할 반복 (최대 depth=8)
5. hole은 `evenodd` fill-rule로 처리

### SVG 조립 (`svg_writer.py`)

- 색상별로 blob 그룹화 → **총 면적 내림차순** 정렬 (큰 영역 = 배경이 먼저 렌더링)
- 각 색상 그룹을 `<g>` 태그로 묶어 `fill` 색상 적용
- upscale 보정: `<g transform="scale(1/upscale)">` 래핑
- 출력: `viewBox`만 사용 (width/height 속성 없음)

---

## 파일 구조

```
vectorizer/
├── pipeline.py           # 전체 파이프라인 진입점 (vectorize 함수)
├── preprocess.py         # Phase 1: 이미지 로드 + 정규화
├── color_quantize.py     # Phase 2: 엣지-우선 분할 + KMeans 색상 할당
├── component_analysis.py # Phase 3: Blob 추출 + 통계
├── contour_vectorize.py  # Phase 4-1: mask → contour → SVG path
├── bezier_fit.py         # Phase 4-2: contour points → cubic Bézier
└── svg_writer.py         # Phase 4-3: SVG 조립
web_vectorizer_server.py  # HTTP 서버
```

---

## 핵심 파라미터

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `num_colors` | 10 | 출력 색상 수 (KMeans k) |
| `upscale` | 1 | 전처리 업스케일 배수 |
| `bezier_error` | 0.8 | Bézier 피팅 허용 오차 (px) |

---

## 설치 및 실행

```bash
pip install opencv-python scikit-learn numpy Pillow

# 웹 서버 실행
python3 web_vectorizer_server.py
# http://localhost:5173
```

---

## 의존성

- `opencv-python` — 이미지 처리, Canny, connectedComponents, contour
- `scikit-learn` — KMeans, MiniBatchKMeans
- `numpy` — 행렬 연산
- `Pillow` — 이미지 로드

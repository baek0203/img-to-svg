import argparse
import base64
import html
import io
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from vectorizer import vectorize as _vectorize_new

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5173
HTML_PATH = BASE_DIR / "web_vectorizer.html"
PAGE1_PATH = BASE_DIR / "page1.html"
PAGE2_PATH = BASE_DIR / "page2.html"
RESULTS_DIR = BASE_DIR / "_web_results"


def _safe_name(name: str) -> str:
    name = re.sub(r"[^0-9A-Za-z._-]+", "-", name).strip("-")
    return name or "pasted-image"


def _result_svg_path(result_id: str) -> Path:
    return RESULTS_DIR / f"{result_id}.svg"


def _result_meta_path(result_id: str) -> Path:
    return RESULTS_DIR / f"{result_id}.json"


def _result_input_path(result_id: str, ext: str) -> Path:
    return RESULTS_DIR / f"{result_id}.input.{ext}"


def _parse_size_from_image_bytes(image_bytes: bytes):
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            return int(im.width), int(im.height)
    except Exception:
        return 0, 0


def _detect_image_ext(image_bytes: bytes) -> str:
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            fmt = (im.format or "").upper()
    except Exception:
        return "png"

    if fmt == "JPEG":
        return "jpg"
    if fmt in {"PNG", "GIF", "WEBP", "BMP"}:
        return fmt.lower()
    return "png"


def _content_type_for_ext(ext: str) -> str:
    ext = ext.lower()
    if ext == "jpg" or ext == "jpeg":
        return "image/jpeg"
    if ext == "png":
        return "image/png"
    if ext == "gif":
        return "image/gif"
    if ext == "webp":
        return "image/webp"
    if ext == "bmp":
        return "image/bmp"
    return "application/octet-stream"




def _build_result_html(result_id: str, meta: dict) -> str:
    file_name = html.escape(meta.get("file_name", "pasted-image"))
    width = int(meta.get("width", 0))
    height = int(meta.get("height", 0))
    pixels = width * height if width and height else 0
    dim_text = f"{width} x {height} px ({pixels:,} pixels)" if pixels else "크기 정보 없음"

    return f"""<!doctype html>
<html lang=\"ko\">
<head>
  <meta charset=\"UTF-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
  <title>{file_name} - Result</title>
  <style>
    :root {{
      --bg: #f3f6fb;
      --panel: #ffffff;
      --text: #1f2937;
      --muted: #6b7280;
      --line: #dbe2ea;
      --blue: #3659ff;
      --blue2: #2848dc;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: "Noto Sans KR", "Malgun Gothic", sans-serif; color: var(--text); background: var(--bg); }}
    .top-section {{ background: #fff; border-bottom: 1px solid var(--line); }}
    .container {{ max-width: 1080px; margin: 0 auto; padding: 0 16px; }}
    .nav {{ height: 62px; display: flex; align-items: center; justify-content: space-between; }}
    .brand {{ display: flex; align-items: center; gap: 8px; font-weight: 700; color: #1f2b3e; }}
    .brand-dot {{ width: 24px; height: 24px; border-radius: 8px; background: var(--blue); }}
    .main {{ padding: 22px 0 50px; }}
    .ShowPage-topBox {{ background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 16px; }}
    .ShowPage-header {{ display: flex; gap: 16px; align-items: center; }}
    .thumbnail img {{ width: 220px; height: 170px; object-fit: contain; border-radius: 10px; border: 1px solid var(--line); background: #fff; }}
    h3 {{ margin: 0 0 8px; font-size: 20px; }}
    .muted {{ color: var(--muted); margin: 0; }}
    .Options-container {{ margin-top: 16px; border-top: 1px solid var(--line); padding-top: 12px; }}
    .Options-options_section_header h6 {{ margin: 0 0 10px; font-size: 14px; color: #334155; }}
    .form-row {{ display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }}
    label.radio {{ display: flex; align-items: center; gap: 6px; font-size: 14px; color: #334155; }}
    .Options-footer {{ display: flex; align-items: center; justify-content: space-between; margin-top: 12px; }}
    .bttn {{ border: 0; border-radius: 10px; background: var(--blue); color: #fff; padding: 10px 14px; font-weight: 700; cursor: pointer; }}
    .bttn:hover {{ background: var(--blue2); }}
    .linklike {{ color: #4b5f7d; font-size: 13px; text-decoration: none; }}
    .next-box {{ margin-top: 22px; border: 1px dashed #9fb3d6; border-radius: 14px; background: #fff; padding: 18px; text-align: center; }}
    .drop_target {{ border: 2px dashed var(--line); border-radius: 12px; padding: 30px 16px; margin-bottom: 12px; }}
    .drop_target_text span {{ font-weight: 700; color: #30425b; }}
    .upload_options {{ display: flex; justify-content: center; gap: 10px; flex-wrap: wrap; }}
    .bttn_dark {{ background: #1f2937; }}
    .bttn_dark:hover {{ background: #111827; }}
    .status {{ margin-top: 8px; font-size: 14px; color: var(--muted); min-height: 21px; }}
    @media (max-width: 700px) {{
      .ShowPage-header {{ flex-direction: column; align-items: flex-start; }}
      .thumbnail img {{ width: 100%; height: auto; }}
    }}
  </style>
</head>
<body id=\"main\">
<div class=\"top-section hidden-print\">
  <div class=\"container\">
    <div class=\"nav\">
      <div class=\"brand\"><div class=\"brand-dot\"></div><span>Vectorizer.AI Clone</span></div>
      <a class=\"linklike\" href=\"/web_vectorizer.html\">처음으로</a>
    </div>
  </div>
</div>

<div class=\"container main\">
  <div class=\"ShowPage-topBox\">
    <div class=\"ShowPage-header\">
      <a class=\"thumbnail\" href=\"/result/{result_id}/input\" target=\"_blank\"><img src=\"/result/{result_id}/input\" alt=\"{file_name}\" /></a>
      <div>
        <h3>{file_name}</h3>
        <p class=\"muted\">{dim_text}</p>
      </div>
    </div>

    <div class=\"Options-container\">
      <form method=\"GET\" action=\"/result/{result_id}/download\">
        <div class=\"Options-options_section_header\"><h6>File Format</h6></div>
        <div class=\"form-row\">
          <label class=\"radio\"><input type=\"radio\" name=\"format\" value=\"svg\" checked /> SVG</label>
          <label class=\"radio\"><input type=\"radio\" name=\"format\" value=\"eps\" disabled /> EPS</label>
          <label class=\"radio\"><input type=\"radio\" name=\"format\" value=\"pdf\" disabled /> PDF</label>
          <label class=\"radio\"><input type=\"radio\" name=\"format\" value=\"dxf\" disabled /> DXF</label>
          <label class=\"radio\"><input type=\"radio\" name=\"format\" value=\"png\" disabled /> PNG</label>
        </div>
        <div class=\"Options-footer\">
          <button type=\"submit\" class=\"bttn\">DOWNLOAD</button>
          <a class=\"linklike\" href=\"/result/{result_id}/svg\" target=\"_blank\">SVG 원본 보기</a>
        </div>
      </form>
    </div>
  </div>

  <div class=\"next-box\" id=\"app-starter-drop-zone\">
    <div class=\"drop_target\" id=\"dropTarget\"><div class=\"drop_target_text\"><span>DRAG NEXT IMAGE HERE</span></div></div>
    <div class=\"upload_options\">
      <button id=\"pickBtn\" class=\"bttn bttn_dark\" type=\"button\">PICK IMAGE TO VECTORIZE</button>
      <span class=\"muted\">or Ctrl+V</span>
    </div>
    <div id=\"nextStatus\" class=\"status\">다음 이미지를 넣으면 새 결과 페이지로 이동합니다.</div>
    <input id=\"fileInput\" type=\"file\" accept=\"image/*\" hidden />
  </div>
</div>

<script>
  const nextStatus = document.getElementById('nextStatus');
  const fileInput = document.getElementById('fileInput');
  const pickBtn = document.getElementById('pickBtn');
  const dropTarget = document.getElementById('dropTarget');

  const defaultOptions = {{
    threshold: null,
    blur: 2,
    upscale: 4,
    turdsize: 10,
    alphamax: 1.3,
    opttolerance: 0.3,
    invert: false,
    color: '#1a1a1a',
    color_mode: false,
    num_colors: 16,
  }};

  function setStatus(msg) {{ nextStatus.textContent = msg; }}

  function blobToBase64(blob) {{
    return new Promise((resolve, reject) => {{
      const r = new FileReader();
      r.onload = () => {{
        const raw = String(r.result || '');
        resolve(raw.includes(',') ? raw.split(',')[1] : raw);
      }};
      r.onerror = reject;
      r.readAsDataURL(blob);
    }});
  }}

  async function processBlob(blob, fileName) {{
    setStatus('변환 중...');
    const imageBase64 = await blobToBase64(blob);

    const vecRes = await fetch('/api/vectorize', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ image_base64: imageBase64, ...defaultOptions }}),
    }});
    const vecData = await vecRes.json();
    if (!vecRes.ok) throw new Error(vecData.error || '변환 실패');

    const saveRes = await fetch('/api/save_result', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{
        image_base64: imageBase64,
        file_name: fileName || 'pasted-image',
        svg: vecData.svg,
      }}),
    }});
    const saveData = await saveRes.json();
    if (!saveRes.ok) throw new Error(saveData.error || '저장 실패');

    window.location.href = saveData.url;
  }}

  pickBtn.addEventListener('click', () => fileInput.click());

  fileInput.addEventListener('change', async (e) => {{
    const file = e.target.files?.[0];
    if (!file) return;
    try {{
      await processBlob(file, file.name.replace(/\\.[^.]+$/, ''));
    }} catch (err) {{
      setStatus('오류: ' + err.message);
    }}
  }});

  document.addEventListener('paste', async (e) => {{
    const items = e.clipboardData?.items || [];
    for (const item of items) {{
      if (item.type.startsWith('image/')) {{
        const blob = item.getAsFile();
        if (!blob) continue;
        try {{
          await processBlob(blob, 'pasted-image');
        }} catch (err) {{
          setStatus('오류: ' + err.message);
        }}
        return;
      }}
    }}
  }});

  dropTarget.addEventListener('dragover', (e) => e.preventDefault());
  dropTarget.addEventListener('drop', async (e) => {{
    e.preventDefault();
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    try {{
      await processBlob(file, file.name.replace(/\\.[^.]+$/, ''));
    }} catch (err) {{
      setStatus('오류: ' + err.message);
    }}
  }});
</script>
</body>
</html>"""


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True  # 서버 종료 시 처리 중인 스레드도 같이 종료


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # BrokenPipe 관련 노이즈 로그 제거
        super().log_message(format, *args)

    def handle_error_quietly(self, exc):
        """클라이언트 연결 끊김은 조용히 무시"""
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return True
        return False

    def _send_json(self, status_code, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # 클라이언트가 먼저 연결을 끊은 경우 — 정상적인 상황

    def _send_file(self, path: Path, content_type: str):
        if not path.exists():
            self.send_error(404, "Not found")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_html_file(self, path: Path):
        if not path.exists():
            self.send_error(404, f"{path.name} not found")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _vectorize(self, payload: dict):
        image_b64 = payload.get("image_base64", "")
        if not image_b64:
            raise ValueError("image_base64 값이 없습니다.")
        image_data = base64.b64decode(image_b64, validate=True)

        num_colors   = int(payload.get("num_colors",   10))
        upscale      = int(payload.get("upscale",       2))
        bezier_error = float(payload.get("bezier_error", 1.5))
        result = _vectorize_new(
            image_input  = image_data,
            num_colors   = num_colors,
            upscale      = upscale,
            bezier_error = bezier_error,
        )
        return result["svg"], [], image_data, result["log"]

    def _save_result(self, payload: dict):
        image_b64 = payload.get("image_base64", "")
        svg = str(payload.get("svg", ""))
        if not image_b64:
            raise ValueError("image_base64 값이 없습니다.")
        if not svg:
            raise ValueError("svg 값이 없습니다.")

        image_data = base64.b64decode(image_b64, validate=True)
        width, height = _parse_size_from_image_bytes(image_data)
        input_ext = _detect_image_ext(image_data)

        file_name = _safe_name(str(payload.get("file_name", "pasted-image")))
        result_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:10]

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        svg_path = _result_svg_path(result_id)
        meta_path = _result_meta_path(result_id)
        input_path = _result_input_path(result_id, input_ext)

        svg_path.write_text(svg, encoding="utf-8")
        input_path.write_bytes(image_data)

        meta = {
            "result_id": result_id,
            "file_name": file_name,
            "width": width,
            "height": height,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_ext": input_ext,
        }
        variants = payload.get("variants")
        if isinstance(variants, list):
            cleaned = []
            for v in variants[:6]:
                if not isinstance(v, dict):
                    continue
                name = str(v.get("name", "Variant"))
                svgv = str(v.get("svg", ""))
                if svgv.strip():
                    cleaned.append({"name": name[:64], "svg": svgv})
            if cleaned:
                meta["variants"] = cleaned
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        return result_id

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ["/", "/index.html", "/page1.html", "/web_vectorizer.html"]:
            front_page = PAGE1_PATH if PAGE1_PATH.exists() else HTML_PATH
            if not front_page.exists():
                self.send_error(404, "front page not found")
                return
            self._send_html_file(front_page)
            return

        if path == "/page2.html":
            if not PAGE2_PATH.exists():
                self.send_error(404, "page2.html not found")
                return
            self._send_html_file(PAGE2_PATH)
            return

        if path.startswith("/api/result/"):
            result_id = path.split("/api/result/", 1)[1].strip("/")
            if not result_id:
                self._send_json(400, {"error": "result_id가 없습니다."})
                return
            meta_path = _result_meta_path(result_id)
            svg_path = _result_svg_path(result_id)
            if not meta_path.exists() or not svg_path.exists():
                self._send_json(404, {"error": "Result not found"})
                return
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            svg = svg_path.read_text(encoding="utf-8", errors="replace")
            self._send_json(
                200,
                {
                    "result_id": result_id,
                    "file_name": meta.get("file_name", "pasted-image"),
                    "width": int(meta.get("width", 0)),
                    "height": int(meta.get("height", 0)),
                    "created_at": meta.get("created_at"),
                    "svg": svg,
                    "variants": meta.get("variants", []),
                },
            )
            return

        if path.startswith("/result/"):
            parts = [p for p in path.split("/") if p]
            if len(parts) >= 2:
                result_id = parts[1]
                meta_path = _result_meta_path(result_id)
                if not meta_path.exists():
                    self.send_error(404, "Result not found")
                    return

                if len(parts) == 2:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    page = _build_result_html(result_id, meta).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)
                    return

                sub = parts[2]
                if sub == "svg":
                    self._send_file(_result_svg_path(result_id), "image/svg+xml; charset=utf-8")
                    return
                if sub == "input":
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    ext = meta.get("input_ext", "png")
                    content_type = _content_type_for_ext(ext)
                    self._send_file(_result_input_path(result_id, ext), content_type)
                    return
                if sub == "download":
                    query = parse_qs(parsed.query)
                    fmt = (query.get("format") or ["svg"])[0].lower()
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    file_name = _safe_name(meta.get("file_name", "vectorized"))
                    if fmt != "svg":
                        fmt = "svg"
                    data = _result_svg_path(result_id).read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{file_name}.{fmt}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

        self.send_error(404, "Not found")

    def do_POST(self):
        parsed = urlparse(self.path)

        if parsed.path not in ["/api/vectorize", "/api/save_result"]:
            self.send_error(404, "Not found")
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0:
                self._send_json(400, {"error": "요청 본문이 비어 있습니다."})
                return

            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8"))

            if parsed.path == "/api/vectorize":
                svg, variants, _image_data, log = self._vectorize(payload)
                self._send_json(200, {"svg": svg, "variants": variants, "log": log})
                return

            if parsed.path == "/api/save_result":
                result_id = self._save_result(payload)
                self._send_json(200, {"result_id": result_id, "url": f"/page2.html?id={result_id}"})
                return

        except (BrokenPipeError, ConnectionResetError):
            pass  # 클라이언트 연결 끊김 — 무시
        except Exception as e:
            self._send_json(500, {"error": str(e)})


def main():
    parser = argparse.ArgumentParser(description="Web SVG vectorizer server")
    parser.add_argument("--host", default=DEFAULT_HOST, help="bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="bind port (default: 5173)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[INFO] Server running: http://localhost:{args.port}/")
    server.serve_forever()


if __name__ == "__main__":
    main()

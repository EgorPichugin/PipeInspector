"""Local video inspection server. Run: python server.py --open."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit
import uuid
import webbrowser


ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PIPEINSPECTOR_DATA", ROOT / "data")).resolve()
LOCK = threading.RLock()
WORKERS = ThreadPoolExecutor(max_workers=1)
ID = re.compile(r"[A-Za-z0-9_-]{1,80}\Z")
JPEG = re.compile(r"[A-Za-z0-9_.-]+\.jpe?g\Z", re.I)
STATUSES = {"pending", "confirmed", "rejected"}


def now_id():
    return uuid.uuid4().hex


def folder(pid):
    if not ID.fullmatch(pid):
        raise FileNotFoundError
    return DATA / pid


def read(pid):
    return json.loads((folder(pid) / "project.json").read_text(encoding="utf-8-sig"))


def save(project):
    directory = folder(project["id"])
    tmp = directory / "project.tmp"
    tmp.write_text(json.dumps(project, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(directory / "project.json")


def initialize():
    DATA.mkdir(parents=True, exist_ok=True)
    demo = DATA / "demo-lateral3"
    packaged = ROOT / "demo" / "lateral3"
    if not demo.exists() and (packaged / "project.json").is_file() and (packaged / "video.mp4").is_file():
        with tempfile.TemporaryDirectory(dir=DATA) as temp:
            staged = Path(temp) / "demo"
            shutil.copytree(packaged, staged)
            staged.rename(demo)
    for path in DATA.glob("*/project.json"):
        p = read(path.parent.name)
        if p["status"] in ("queued", "running"):
            p.update(status="error", message="Analysis was interrupted. Retry to continue.")
            save(p)


def runtime():
    modules = ("cv2", "torch", "torchvision", "numpy", "PIL", "fsspec", "requests")
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    return {"analysis_available": not missing,
            "message": ("Install requirements.txt or run Install_models.cmd, then restart the app. Missing: "
                        + ", ".join(missing)) if missing else ""}


def video_duration(video):
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps > 0 and count > 0:
            return count / fps
        raise ValueError("Could not read the video duration.")
    finally:
        cap.release()


def run_analysis(pid):
    directory = folder(pid)
    def progress(percent, message):
        with LOCK:
            p = read(pid)
            p.update(progress=int(percent), message=str(message), status="running")
            save(p)
    try:
        progress(0, "Preparing models")
        status = runtime()
        if not status["analysis_available"]:
            raise RuntimeError(status["message"])
        from engine import analyze
        p = read(pid)
        duration = video_duration(directory / "video.mp4")
        with LOCK:
            p.update(duration_s=duration)
            save(p)
        results = analyze(directory / "video.mp4", directory, progress,
                          p["masks"], p["resnet_threshold"], p["yolo_threshold"])
        for event in results:
            event.update(status="pending", distance_m=None, comment="", source="model")
        with LOCK:
            p = read(pid)
            manual = [e for e in p["findings"] if e["source"] == "manual"]
            p.update(findings=results + manual, status="ready", progress=100, message="Ready")
            save(p)
    except Exception as error:
        with LOCK:
            p = read(pid)
            p.update(status="error", message=f"{type(error).__name__}: {str(error)[:650]}")
            save(p)


def number(value, low, high):
    if isinstance(value, bool):
        raise ValueError("A number is required.")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError("A number is required.") from None
    if not math.isfinite(x) or not low <= x <= high:
        raise ValueError(f"Value must be between {low} and {high}.")
    return x


def metadata(data):
    result = {}
    if "distance_m" in data:
        d = data["distance_m"]
        result["distance_m"] = None if d in ("", None) else number(d, 0, 1000000)
    if "comment" in data:
        if not isinstance(data["comment"], str) or len(data["comment"]) > 5000:
            raise ValueError("Comment must be 5,000 characters or shorter.")
        result["comment"] = data["comment"]
    if "status" in data:
        if data["status"] not in STATUSES:
            raise ValueError("Unknown review status.")
        result["status"] = data["status"]
    return result


def screenshot(video, t, supplied=None):
    if supplied:
        prefix = "data:image/jpeg;base64,"
        if not isinstance(supplied, str) or not supplied.startswith(prefix):
            raise ValueError("A JPEG is required.")
        blob = base64.b64decode(supplied[len(prefix):], validate=True)
        if not blob.startswith(b"\xff\xd8\xff") or not blob.endswith(b"\xff\xd9"):
            raise ValueError("Invalid JPEG.")
        return blob
    try:
        import cv2
        cap = cv2.VideoCapture(str(video))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if ok:
                encoded, array = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if encoded:
                    return array.tobytes()
        finally:
            cap.release()
    except ImportError:
        pass
    if shutil.which("ffmpeg"):
        out = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(video),
                              "-frames:v", "1", "-c:v", "mjpeg", "-f", "image2pipe", "pipe:1"],
                             capture_output=True, timeout=45)
        if out.returncode == 0 and out.stdout:
            return out.stdout
    raise ValueError("Could not extract a frame. Choose a time inside the video and check the dependencies.")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def payload(self, status, body, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def respond(self, data, status=200):
        self.payload(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def body_size(self, maximum):
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise ValueError("Request length is missing.") from None
        if not 0 < n <= maximum:
            raise ValueError("Invalid request length.")
        return n

    def get_json(self):
        value = json.loads(self.rfile.read(self.body_size(24 * 1024 * 1024)))
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object.")
        return value

    def stream(self, path, mime):
        with path.open("rb") as src:
            length = path.stat().st_size
            start, end = 0, length-1
            rng = self.headers.get("Range")
            if rng:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", rng)
                if match and any(match.groups()):
                    a, b = match.groups()
                    start = int(a) if a else max(0, length-int(b))
                    end = min(int(b), length-1) if a and b else length-1
                else:
                    start = length
                if start >= length or end < start:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{length}")
                    self.end_headers()
                    return
            self.send_response(206 if rng else 200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(end-start+1))
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{length}")
            self.end_headers()
            if self.command != "HEAD":
                src.seek(start)
                remaining = end-start+1
                while remaining:
                    block = src.read(min(256*1024, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)

    def upload(self, q):
        n = self.body_size(32 * 1024**3)
        name = q.get("name", [""])[0].strip()
        if not 1 <= len(name) <= 160:
            raise ValueError("Enter a survey name of up to 160 characters.")
        masks = json.loads(q.get("masks", ["[]"])[0])
        if not isinstance(masks, list) or len(masks)>64 or not all(
            isinstance(r, list) and len(r)==4 and all(type(x) is int and x>=0 for x in r)
            and r[2]>0 and r[3]>0 for r in masks):
            raise ValueError("Invalid masking rectangle format.")
        res = number(q.get("resnet_threshold", [.30])[0], .00001, 1)
        yolo = number(q.get("yolo_threshold", [.25])[0], .00001, 1)
        pid = now_id()
        p = dict(id=pid, name=name, created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), status="queued",
                 progress=0, duration_s=0, message="Queued", findings=[], masks=masks,
                 resnet_threshold=res, yolo_threshold=yolo)
        with tempfile.TemporaryDirectory(dir=DATA) as temp:
            dst = Path(temp) / "staged"
            (dst / "frames").mkdir(parents=True)
            with (dst / "video.mp4").open("wb") as f:
                while n:
                    buf = self.rfile.read(min(n, 1024*1024))
                    if not buf:
                        raise ValueError("Upload was interrupted.")
                    f.write(buf)
                    n -= len(buf)
            with (dst / "video.mp4").open("rb") as f:
                if b"ftyp" not in f.read(64):
                    raise ValueError("Select an MP4 video.")
            (dst / "project.json").write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
            dst.rename(folder(pid))
        WORKERS.submit(run_analysis, pid)
        self.respond(p, 201)

    def route(self):
        url = urlsplit(self.path)
        parts = [unquote(s) for s in url.path.split("/") if s]
        q = parse_qs(url.query)
        method = "GET" if self.command == "HEAD" else self.command
        # Only accept same-origin browser mutations to this local application.
        origin = self.headers.get("Origin")
        if method in ("PATCH","POST") and origin and origin != "http://" + self.headers.get("Host", ""):
            return self.respond({"error":"Invalid request origin."},403)
        host = self.headers.get("Host","").split(":")[0].lower()
        if host not in ("127.0.0.1","localhost"):
            return self.respond({"error":"Local access only."},403)
        if method == "GET" and (not parts or (len(parts)==2 and parts[0]=="static" and parts[1] in ("app.js","style.css","index.html"))):
            path = ROOT / "static" / (parts[-1] if parts else "index.html")
            return self.stream(path, {".html":"text/html",".js":"text/javascript",".css":"text/css"}[path.suffix]+"; charset=utf-8")
        if parts==["api","runtime"] and method=="GET":
            return self.respond(runtime())
        if parts[:2]!=["api","projects"]:
            raise FileNotFoundError
        if len(parts)==2:
            if method=="POST":
                return self.upload(q)
            if method=="GET":
                with LOCK:
                    all_projects = [read(f.parent.name) for f in DATA.glob("*/project.json")]
                return self.respond([{k:v for k,v in p.items() if k!="findings"} for p in
                                     sorted(all_projects,key=lambda p:p.get("created_at",""),reverse=True)])
            raise FileNotFoundError
        pid = parts[2]
        with LOCK:
            p = read(pid)
        rest = parts[3:]
        directory = folder(pid)
        if method=="GET":
            if not rest:
                return self.respond(p)
            if rest==["video"]:
                return self.stream(directory / "video.mp4","video/mp4")
            if len(rest)==2 and rest[0]=="frames" and JPEG.fullmatch(rest[1]):
                return self.stream(directory/"frames"/rest[1],"image/jpeg")
            if rest==["preview"]:
                t = number(q.get("time_s",[0])[0],0,p["duration_s"])
                return self.payload(200,screenshot(directory/"video.mp4",t),"image/jpeg")
            if rest==["export.csv"]:
                buf = io.StringIO(newline="")
                writer = csv.writer(buf)
                keys=("id","source","time_s","start_s","end_s","resnet_score","yolo_score","distance_m","status","comment","frame")
                writer.writerow(("section","type",*keys))
                for e in p["findings"]:
                    kind = e.get("type") or ("manual_observation" if e["source"] == "manual" else "displaced_joint")
                    row = [p["name"], kind, *(e.get(k) for k in keys)]
                    writer.writerow(["'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v for v in row])
                return self.payload(200,buf.getvalue().encode("utf-8-sig"),"text/csv; charset=utf-8")
        if method=="POST" and rest==["retry"]:
            with LOCK:
                p = read(pid)
                if p["status"]!="error":
                    return self.respond({"error":"Only failed surveys can be retried."},409)
                p.update(status="queued",progress=0,message="Queued")
                save(p)
                WORKERS.submit(run_analysis,pid)
            return self.respond(p)
        if p["status"]!="ready" and method in ("PATCH","POST"):
            return self.respond({"error":"Wait for analysis to finish."},409)
        if method=="PATCH" and len(rest)==2 and rest[0]=="findings":
            changes=metadata(self.get_json())
            with LOCK:
                p=read(pid)
                event=next((e for e in p["findings"] if e["id"]==rest[1]),None)
                if event is None:
                    raise FileNotFoundError
                event.update(changes)
                save(p)
            return self.respond(event)
        if method=="POST" and rest==["findings"]:
            data=self.get_json()
            t=number(data.get("time_s"),0,p["duration_s"])
            event_id=now_id()
            frame=event_id+".jpg"
            event=dict(id=event_id, time_s=t,start_s=t,end_s=t,resnet_score=None,yolo_score=None,
                       box=None,frame=frame,status="confirmed",distance_m=None,comment="",source="manual")
            event.update(metadata(data))
            (directory/"frames"/frame).write_bytes(screenshot(directory/"video.mp4",t,data.get("jpeg_data_url")))
            with LOCK:
                p=read(pid)
                p["findings"].append(event)
                save(p)
            return self.respond(event,201)
        raise FileNotFoundError

    def dispatch(self):
        try:
            self.route()
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass
        except FileNotFoundError:
            self.respond({"error":"Not found."},404)
        except (ValueError, TypeError) as error:
            self.respond({"error":str(error)},400)
        except Exception as error:
            self.log_error("%s", error)
            self.respond({"error":"Server error: "+str(error)},500)

    do_GET = do_POST = do_PATCH = do_HEAD = dispatch


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--port",type=int,default=8765)
    cli.add_argument("--open",action="store_true")
    args=cli.parse_args()
    server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    initialize()
    url=f"http://127.0.0.1:{server.server_port}/"
    print(url,flush=True)
    if args.open:
        threading.Timer(.4,webbrowser.open,args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

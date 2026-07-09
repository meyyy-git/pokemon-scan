# Pokemon card scanner untuk streaming.
# Jalankan: python app.py
#   Overlay OBS : http://localhost:8710/overlay  (Browser Source, 1920x1080, transparan)
#   Panel kontrol: http://localhost:8710/control
import json
import threading
import time
from pathlib import Path

import cv2
import httpx
import imagehash
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi import WebSocket, WebSocketDisconnect
from PIL import Image

# ponytail: bungkam noise "WinError 10054" bawaan asyncio Windows saat
# browser/OBS memutus koneksi mendadak — bukan error, server tetap jalan.
from asyncio import proactor_events

_orig_lost = proactor_events._ProactorBasePipeTransport._call_connection_lost


def _quiet_lost(self, exc):
    try:
        _orig_lost(self, exc)
    except ConnectionResetError:
        pass


proactor_events._ProactorBasePipeTransport._call_connection_lost = _quiet_lost

# ---- Konfigurasi ----
CAM_INDEX = 0          # index kamera scan (ganti kalau salah kamera)
FRAME_W, FRAME_H = 1280, 720
HASH_SIZE = 16
MATCH_THRESHOLD = 96   # jarak hamming maks (dari 256 bit); naikkan kalau sering tidak kenal
STABLE_FRAMES = 6      # frame berturut-turut dengan match sama sebelum tampil
CLEAR_FRAMES = 45      # frame tanpa kartu sebelum overlay dibersihkan (~1.5 detik)
MIN_AREA_RATIO = 0.04  # kartu minimal 4% luas frame
WARP_W, WARP_H = 245, 342
PORT = 8710

ROOT = Path(__file__).parent
DATA = ROOT / "data"
STATIC = ROOT / "static"
CONFIG = DATA / "config.json"

if CONFIG.exists():
    CAM_INDEX = json.loads(CONFIG.read_text()).get("cam", CAM_INDEX)

# ---- Index ----
CARDS = json.loads((DATA / "cards.json").read_text(encoding="utf-8"))
HASHES = np.load(DATA / "hashes.npy")  # (N, 32) uint8
print(f"Index dimuat: {len(CARDS)} kartu")

# ---- State bersama (CV thread -> web) ----
state_lock = threading.Lock()
state = {"version": 0, "card": None, "candidates": []}
cam_request = [CAM_INDEX]  # index kamera yang diminta; cv_loop pindah saat berubah
AVAILABLE_CAMS: list[int] = []
latest_jpeg: bytes | None = None
price_cache: dict[str, dict | None] = {}
idr_rate: list = [None, 0.0]  # [rate, timestamp]


def bump_state(card, candidates):
    with state_lock:
        state["card"] = card
        state["candidates"] = candidates
        state["version"] += 1


# ---- Harga ----
def get_idr_rate():
    if idr_rate[0] is None or time.time() - idr_rate[1] > 86400:
        try:
            r = httpx.get("https://open.er-api.com/v6/latest/USD", timeout=5)
            idr_rate[0] = r.json()["rates"]["IDR"]
            idr_rate[1] = time.time()
        except Exception:
            pass
    return idr_rate[0]


def fetch_price(lang: str, card_id: str) -> dict | None:
    """Rentang harga USD antar varian dari TCGdex. None kalau gagal/offline."""
    key = f"{lang}/{card_id}"
    if key in price_cache:
        return price_cache[key]
    result = None
    try:
        r = httpx.get(f"https://api.tcgdex.net/v2/{lang}/cards/{card_id}", timeout=5)
        tp = r.json().get("pricing", {}).get("tcgplayer") or {}
        prices = [v["marketPrice"] for k, v in tp.items()
                  if isinstance(v, dict) and v.get("marketPrice")]
        if prices:
            lo, hi = min(prices), max(prices)
            rate = get_idr_rate()
            result = {
                "usd_low": lo, "usd_high": hi,
                "idr_low": round(lo * rate) if rate else None,
                "idr_high": round(hi * rate) if rate else None,
            }
    except Exception:
        pass
    price_cache[key] = result
    return result


def card_payload(idx: int) -> dict:
    c = CARDS[idx]
    return {**c, "idx": idx, "img": f"/card-image/{idx}",
            "price": fetch_price(c.get("lang", "en"), c["id"])}


# ---- Computer vision ----
def order_corners(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_card_quad(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = MIN_AREA_RATIO * frame.shape[0] * frame.shape[1]
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < min_area:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx
    return None


def warp_card(frame, quad):
    corners = order_corners(quad)  # tl, tr, br, bl
    w = max(np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3]))
    h = max(np.linalg.norm(corners[3] - corners[0]), np.linalg.norm(corners[2] - corners[1]))
    dst = np.array([[0, 0], [WARP_W - 1, 0], [WARP_W - 1, WARP_H - 1], [0, WARP_H - 1]],
                   dtype=np.float32)
    m = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(frame, m, (WARP_W, WARP_H))
    if w > h:  # kartu tergeletak miring 90 derajat
        warped = cv2.resize(cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE), (WARP_W, WARP_H))
    return warped


def match(warped) -> tuple[list[tuple[int, int]], int]:
    """Top-5 (index, jarak) — coba orientasi normal dan terbalik 180."""
    best = None
    for img in (warped, cv2.rotate(warped, cv2.ROTATE_180)):
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        q = np.packbits(imagehash.phash(pil, hash_size=HASH_SIZE).hash.flatten())
        dists = np.unpackbits(HASHES ^ q, axis=1).sum(axis=1)
        if best is None or dists.min() < best.min():
            best = dists
    top = np.argsort(best)[:5]
    return [(int(i), int(best[i])) for i in top], int(best[top[0]])


def probe_cameras(max_idx=6) -> list[int]:
    found = []
    for i in range(max_idx):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            found.append(i)
        cap.release()
    return found


def open_cam(i):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    print(f"Kamera {i} {'aktif' if cap.isOpened() else 'GAGAL dibuka'}.")
    return cap


def cv_loop():
    global latest_jpeg
    current = cam_request[0]
    cap = open_cam(current)

    candidate_idx, streak, empty_streak = None, 0, 0
    shown_idx = None
    while True:
        if cam_request[0] != current:
            cap.release()
            current = cam_request[0]
            cap = open_cam(current)
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.5)
            continue

        quad = find_card_quad(frame)
        label = ""
        if quad is None:
            empty_streak += 1
            streak, candidate_idx = 0, None
            if shown_idx is not None and empty_streak >= CLEAR_FRAMES:
                shown_idx = None
                bump_state(None, [])
        else:
            empty_streak = 0
            top, dist = match(warp_card(frame, quad))
            idx = top[0][0]
            if dist <= MATCH_THRESHOLD:
                streak = streak + 1 if idx == candidate_idx else 1
                candidate_idx = idx
                label = f"{CARDS[idx]['name']} d={dist}"
                if streak >= STABLE_FRAMES and idx != shown_idx:
                    shown_idx = idx
                    bump_state(card_payload(idx),
                               [{**CARDS[i], "idx": i, "img": f"/card-image/{i}", "dist": d}
                                for i, d in top])
            else:
                label = f"? d={dist}"
                streak, candidate_idx = 0, None
            cv2.drawContours(frame, [quad], -1, (0, 255, 0), 3)

        if label:
            cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            latest_jpeg = jpg.tobytes()


# ---- Web ----
app = FastAPI()


@app.get("/overlay")
def overlay():
    return HTMLResponse((STATIC / "overlay.html").read_text(encoding="utf-8"))


@app.get("/control")
def control():
    return HTMLResponse((STATIC / "control.html").read_text(encoding="utf-8"))


@app.get("/card-image/{idx}")
def card_image(idx: int):
    if not 0 <= idx < len(CARDS):
        return HTMLResponse(status_code=404)
    path = DATA / "images" / CARDS[idx]["file"]
    media = "image/png" if path.suffix == ".png" else "image/webp"
    return FileResponse(path, media_type=media)


@app.post("/api/select/{idx}")
def select(idx: int):
    if not 0 <= idx < len(CARDS):
        return {"ok": False}
    with state_lock:
        cands = state["candidates"]
    bump_state(card_payload(idx), cands)
    return {"ok": True}


@app.get("/api/cameras")
def cameras():
    return {"available": AVAILABLE_CAMS, "current": cam_request[0]}


@app.post("/api/camera/{idx}")
def set_camera(idx: int):
    cam_request[0] = idx
    CONFIG.write_text(json.dumps({"cam": idx}))
    return {"ok": True}


@app.post("/api/dismiss")
def dismiss():
    bump_state(None, [])
    return {"ok": True}


@app.get("/debug")
def debug_stream():
    def gen():
        while True:
            if latest_jpeg:
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + latest_jpeg + b"\r\n"
            time.sleep(0.1)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=f")


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    import asyncio
    seen = -1
    try:
        while True:
            with state_lock:
                if state["version"] != seen:
                    seen = state["version"]
                    payload = json.dumps({"card": state["card"],
                                          "candidates": state["candidates"]})
                else:
                    payload = None
            if payload:
                await sock.send_text(payload)
            await asyncio.sleep(0.15)
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    print("Deteksi kamera yang tersedia...")
    AVAILABLE_CAMS = probe_cameras()
    print(f"Kamera ditemukan: {AVAILABLE_CAMS}")
    if AVAILABLE_CAMS and cam_request[0] not in AVAILABLE_CAMS:
        cam_request[0] = AVAILABLE_CAMS[0]
    threading.Thread(target=cv_loop, daemon=True).start()
    print(f"Overlay : http://localhost:{PORT}/overlay")
    print(f"Kontrol : http://localhost:{PORT}/control")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")

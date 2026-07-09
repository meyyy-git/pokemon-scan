# Self-check: simulasi kartu di frame kamera (miring + noise), pastikan pipeline
# deteksi -> warp -> match mengenali kartu yang benar. Pakai: python test_match.py
import cv2
import numpy as np

import app

CARD_ID = "swsh3-136"  # Furret, ada di index tes


def make_frame(card_id, angle_deg=8):
    entry = next(c for c in app.CARDS if c["id"] == card_id and c.get("lang", "en") == "en")
    img = cv2.imread(str(app.DATA / "images" / entry["file"]))
    assert img is not None, "gambar kartu tidak ditemukan — jalankan setup_index.py dulu"
    img = cv2.resize(img, (360, 500))
    frame = np.full((720, 1280, 3), 70, np.uint8)  # meja abu-abu
    h, w = img.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    # sedikit perspektif + rotasi, taruh di tengah frame
    dst = np.array([[470, 120], [820, 140], [800, 610], [450, 590]], np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    cv2.warpPerspective(img, m, (1280, 720), dst=frame, borderMode=cv2.BORDER_TRANSPARENT)
    noise = np.random.default_rng(1).normal(0, 6, frame.shape).astype(np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def run():
    frame = make_frame(CARD_ID)
    quad = app.find_card_quad(frame)
    assert quad is not None, "kartu tidak terdeteksi di frame"
    top, dist = app.match(app.warp_card(frame, quad))
    got = app.CARDS[top[0][0]]["id"]
    print(f"terdeteksi: {got} (jarak {dist}), kandidat: "
          f"{[(app.CARDS[i]['name'], d) for i, d in top[:3]]}")
    assert got == CARD_ID, f"salah match: {got}"
    assert dist <= app.MATCH_THRESHOLD, f"jarak {dist} di atas threshold"
    print("OK — pipeline deteksi + matching bekerja.")


if __name__ == "__main__":
    run()

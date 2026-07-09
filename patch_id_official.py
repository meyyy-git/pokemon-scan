# Scrape situs resmi Pokemon TCG Indonesia (asia.pokemon-card.com/id): semua set
# dari era Matahari & Bulan sampai Evolusi Mega (termasuk "Ancaman Bayangan"/MA5),
# lalu tambahkan langsung ke index (cards.json + hashes.npy) tanpa rebuild penuh.
# Resumable: aman dijalankan ulang, hanya kartu baru yang diambil.
# Pakai: python patch_id_official.py
import asyncio
import html as htmlmod
import json
import re
import sys
from pathlib import Path

import httpx
import imagehash
import numpy as np
from PIL import Image

BASE = "https://asia.pokemon-card.com"
DATA = Path(__file__).parent / "data"
IMG_DIR = DATA / "images" / "id-official"
MANIFEST = DATA / "id_official.json"
HASH_SIZE = 16
CONCURRENCY = 6

RE_DETAIL = re.compile(r"/id/card-search/detail/(\d+)/")
RE_EXPANSION = re.compile(
    r'class="expansionCode" value="([^"]+)"\s*>\s*<label[^>]*>([^<]+)</label>')
RE_H1 = re.compile(r"<h1[^>]*>(.*?)</h1>", re.S)
RE_NUMBER = re.compile(r"collectorNumber[^>]*>\s*([^<]+?)\s*<")


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {}


def save_manifest(m: dict):
    MANIFEST.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")


async def get_text(client, url) -> str:
    r = await client.get(url)
    r.raise_for_status()
    return r.text


async def fetch_expansions(client) -> list[tuple[str, str]]:
    html = await get_text(client, f"{BASE}/id/card-search/")
    return RE_EXPANSION.findall(html)


async def fetch_detail_ids(client, code: str) -> list[str]:
    ids, page = [], 1
    while True:
        html = await get_text(
            client, f"{BASE}/id/card-search/list/?expansionCodes={code}&pageNo={page}")
        found = [i for i in RE_DETAIL.findall(html) if i not in ids]
        if not found:
            return ids
        ids += found
        page += 1


async def scrape_card(client, sem, did: str, set_name: str, manifest, counter):
    async with sem:
        try:
            html = await get_text(client, f"{BASE}/id/card-search/detail/{did}/")
            h1 = RE_H1.search(html).group(1)
            name = re.sub(r"<[^>]+>", "", re.sub(r"<span.*?</span>", "", h1, flags=re.S)).strip()
            num_m = RE_NUMBER.search(html)
            local_id = num_m.group(1).strip() if num_m else ""
            dest = IMG_DIR / f"{did}.png"
            if not dest.exists():
                r = await client.get(f"{BASE}/id/card-img/id{int(did):08d}.png")
                r.raise_for_status()
                dest.write_bytes(r.content)
            manifest[did] = {
                "id": f"idweb-{did}", "lang": "id", "name": htmlmod.unescape(name),
                "localId": local_id, "set": htmlmod.unescape(set_name),
                "file": f"id-official/{did}.png",
            }
        except Exception as e:
            print(f"  gagal {did}: {e}")
        counter[0] += 1
        if counter[0] % 100 == 0:
            print(f"  {counter[0]} kartu di-scrape...")
            save_manifest(manifest)
        await asyncio.sleep(0.05)  # ponytail: rate limit sopan ke situs resmi


async def scrape():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    async with httpx.AsyncClient(timeout=30, follow_redirects=True,
                                 headers={"User-Agent": "Mozilla/5.0"}) as client:
        expansions = await fetch_expansions(client)
        print(f"{len(expansions)} set ditemukan di situs resmi.")
        sem = asyncio.Semaphore(CONCURRENCY)
        counter = [0]
        for code, set_name in expansions:
            ids = await fetch_detail_ids(client, code)
            todo = [i for i in ids if i not in manifest]
            print(f"[{code}] {set_name}: {len(ids)} kartu ({len(todo)} baru)")
            await asyncio.gather(*(scrape_card(client, sem, i, set_name, manifest, counter)
                                   for i in todo))
            save_manifest(manifest)
    save_manifest(manifest)
    return manifest


def update_index(manifest: dict):
    """Tambahkan kartu official ID ke index tanpa rebuild penuh."""
    cards = json.loads((DATA / "cards.json").read_text(encoding="utf-8"))
    hashes = np.load(DATA / "hashes.npy")
    keep = [(c, h) for c, h in zip(cards, hashes) if not c["id"].startswith("idweb-")]
    cards = [c for c, _ in keep]
    hash_list = [h for _, h in keep]
    added = 0
    for entry in manifest.values():
        path = DATA / "images" / entry["file"]
        if not path.exists():
            continue
        try:
            with Image.open(path) as im:
                h = imagehash.phash(im.convert("RGB"), hash_size=HASH_SIZE)
        except Exception as e:
            print(f"  hash gagal {entry['id']}: {e}")
            continue
        cards.append(entry)
        hash_list.append(np.packbits(h.hash.flatten()))
        added += 1
    (DATA / "cards.json").write_text(json.dumps(cards, ensure_ascii=False), encoding="utf-8")
    np.save(DATA / "hashes.npy", np.array(hash_list, dtype=np.uint8))
    print(f"Index diperbarui: +{added} kartu official ID, total {len(cards)} kartu.")


if __name__ == "__main__":
    try:
        manifest = asyncio.run(scrape())
    except KeyboardInterrupt:
        sys.exit("Dibatalkan. Jalankan lagi untuk melanjutkan (resumable).")
    print("Hitung pHash & perbarui index...")
    update_index(manifest)

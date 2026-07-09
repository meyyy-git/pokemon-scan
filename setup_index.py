# Setup index: download katalog + gambar kartu dari TCGdex (EN + ID), tambal subset EN
# yang tidak punya gambar di TCGdex dari images.pokemontcg.io, lalu hitung pHash.
# Pakai: python setup_index.py            (semua; resumable, aman dijalankan ulang)
#        python setup_index.py --set swsh3   (satu set EN saja, untuk tes)
import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx
import imagehash
import numpy as np
from PIL import Image

API = "https://api.tcgdex.net/v2"
DATA = Path(__file__).parent / "data"
IMG_DIR = DATA / "images"
HASH_SIZE = 16  # 256-bit pHash
LANGS = ["en", "id"]

# Subset EN tanpa gambar di TCGdex -> set id di images.pokemontcg.io
PATCH_SETS = {
    "swsh12.5gg": "swsh12pt5gg",  # Crown Zenith Galarian Gallery
    "swsh9.5tg": "swsh9tg",       # Brilliant Stars Trainer Gallery
    "swsh11.5tg": "swsh11tg",     # Lost Origin Trainer Gallery
    "swsh12.5tg": "swsh12tg",     # Silver Tempest Trainer Gallery
    "swsh4.5sv": "swsh45sv",      # Shining Fates Shiny Vault
    "sm3.5": "sm35",              # Shining Legends
    "sm7.5": "sm75",              # Dragon Majesty
    "sve": "sve",                 # Scarlet & Violet Energy
}


def migrate_flat_images():
    """Versi lama menyimpan gambar EN langsung di data/images/. Pindahkan ke en/."""
    en_dir = IMG_DIR / "en"
    en_dir.mkdir(parents=True, exist_ok=True)
    moved = 0
    for f in IMG_DIR.glob("*.webp"):
        f.rename(en_dir / f.name)
        moved += 1
    if moved:
        print(f"Migrasi: {moved} gambar dipindah ke images/en/")


async def fetch_json(client, url):
    r = await client.get(url)
    r.raise_for_status()
    return r.json()


async def download_one(client, sem, url, dest: Path, counter):
    if dest.exists():
        return
    async with sem:
        try:
            r = await client.get(url)
            r.raise_for_status()
            dest.write_bytes(r.content)
        except Exception as e:
            print(f"  gagal {dest.stem}: {e}")
        counter[0] += 1
        if counter[0] % 250 == 0:
            print(f"  {counter[0]} gambar didownload...")


async def collect_lang(client, lang, set_filter):
    """Daftar kartu satu bahasa + job download gambarnya."""
    if set_filter:
        data = await fetch_json(client, f"{API}/{lang}/sets/{set_filter}")
        cards = data["cards"]
    else:
        cards = await fetch_json(client, f"{API}/{lang}/cards")
    sets = await fetch_json(client, f"{API}/{lang}/sets")
    set_names = {s["id"]: s["name"] for s in sets}
    entries, jobs = [], []
    for c in cards:
        if not c.get("image"):
            continue
        dest = IMG_DIR / lang / f"{c['id']}.webp"
        jobs.append((c["image"] + "/low.webp", dest))
        set_id = c["id"].rsplit("-", 1)[0]
        entries.append({
            "id": c["id"], "lang": lang, "name": c["name"],
            "localId": str(c.get("localId", "")),
            "set": set_names.get(set_id, set_id),
            "file": f"{lang}/{c['id']}.webp",
        })
    return entries, jobs


async def collect_patches(client):
    """Subset EN yang gambarnya diambil dari images.pokemontcg.io (format PNG)."""
    entries, jobs = [], []
    for tcgdex_set, ptcgio_set in PATCH_SETS.items():
        try:
            data = await fetch_json(client, f"{API}/en/sets/{tcgdex_set}")
        except Exception as e:
            print(f"  set {tcgdex_set} gagal: {e}")
            continue
        for c in data["cards"]:
            local = str(c.get("localId", ""))
            url = f"https://images.pokemontcg.io/{ptcgio_set}/{local}.png"
            dest = IMG_DIR / "en" / f"{c['id']}.png"
            jobs.append((url, dest))
            entries.append({
                "id": c["id"], "lang": "en", "name": c["name"],
                "localId": local, "set": data["name"],
                "file": f"en/{c['id']}.png",
            })
    return entries, jobs


async def main(set_filter):
    migrate_flat_images()
    (IMG_DIR / "id").mkdir(parents=True, exist_ok=True)
    all_entries, all_jobs = [], []
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        if set_filter:
            print(f"Mode tes: set {set_filter} (EN) saja")
            entries, jobs = await collect_lang(client, "en", set_filter)
            all_entries += entries
            all_jobs += jobs
        else:
            for lang in LANGS:
                print(f"Ambil daftar kartu [{lang}]...")
                entries, jobs = await collect_lang(client, lang, None)
                print(f"  {len(entries)} kartu dengan gambar")
                all_entries += entries
                all_jobs += jobs
            print("Ambil daftar subset tambalan (images.pokemontcg.io)...")
            entries, jobs = await collect_patches(client)
            print(f"  {len(entries)} kartu tambalan")
            all_entries += entries
            all_jobs += jobs
            manifest = DATA / "id_official.json"
            if manifest.exists():  # hasil patch_id_official.py ikut dipertahankan
                extra = list(json.loads(manifest.read_text(encoding="utf-8")).values())
                print(f"  {len(extra)} kartu official ID dari manifest")
                all_entries += extra

        print("Download gambar (skip yang sudah ada)...")
        sem = asyncio.Semaphore(8)
        counter = [0]
        await asyncio.gather(*(download_one(client, sem, u, d, counter)
                               for u, d in all_jobs))

    print("Hitung pHash...")
    index_cards, hashes = [], []
    for i, e in enumerate(all_entries):
        path = IMG_DIR / e["file"]
        if not path.exists():
            continue
        try:
            with Image.open(path) as im:
                h = imagehash.phash(im.convert("RGB"), hash_size=HASH_SIZE)
        except Exception as ex:
            print(f"  hash gagal {e['id']}: {ex}")
            continue
        index_cards.append(e)
        hashes.append(np.packbits(h.hash.flatten()))
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(all_entries)} di-hash...")

    DATA.joinpath("cards.json").write_text(
        json.dumps(index_cards, ensure_ascii=False), encoding="utf-8")
    np.save(DATA / "hashes.npy", np.array(hashes, dtype=np.uint8))
    print(f"Selesai: {len(index_cards)} kartu terindex -> data/cards.json + data/hashes.npy")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", help="hanya satu set EN (misal swsh3), untuk tes")
    args = ap.parse_args()
    try:
        asyncio.run(main(args.set))
    except KeyboardInterrupt:
        sys.exit("Dibatalkan. Jalankan lagi untuk melanjutkan (download resumable).")

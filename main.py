import os
import time
import json
import random
import requests
import pandas as pd
import numpy as np
import cv2

from bs4 import BeautifulSoup
from PIL import Image
from io import BytesIO
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor, as_completed

import imagehash
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

# CONFIGURARE GENERALA

# Fisierul Parquet de input
PARQUET_PATH = "data/logos.snappy.parquet"

# Dimensiunea standard pentru toate logo-urile
IMG_SIZE = 256

# Timeout pentru request-uri HTTP
TIMEOUT = 8

# Numar de thread-uri pentru procesare paralela
MAX_WORKERS = 10

# Praguri pentru similaritate
PHASH_MAX_BITS = 10
BASE_THRESHOLD = 0.80
SIM_THRESHOLD = 0.85

# Cuvinte cheie care indica un logo in numele fisierului
LOGO_KEYWORDS = [
    "logo", "brand", "logotype", "site-logo", "header-logo"
]

# Fisiere si directoare de output
LOGO_DIR = "logos"
FAILED_LOG_PATH = "failed_domains.txt"
OUTPUT_JSON = "logo_groups.json"
OUTPUT_HTML = "logo_groups_visualization.html"

# Configurare HTML
RANDOM_GROUPS = 5
MIN_GROUP_SIZE = 2
MAX_LOGOS_PER_GROUP = 12

os.makedirs(LOGO_DIR, exist_ok=True)

# FUNCTII UTILE IMAGINI

def download_image(url):
    """
    Descarca o imagine de la URL si o converteste
    intr-un format OpenCV standardizat
    """
    r = requests.get(url, timeout=TIMEOUT)
    pil = Image.open(BytesIO(r.content)).convert("RGBA")
    img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGBA2BGR)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def looks_like_logo_filename(src: str) -> bool:
    """
    Verifica daca numele fisierului sugereaza ca imaginea este logo
    """
    s = src.lower()
    return any(k in s for k in LOGO_KEYWORDS)

# FILTRU LOGO-LIKENESS

def is_likely_logo(img):
    """
    Elimina imagini fotografice folosind doua criterii simple:
    - densitate mare de muchii
    - foarte multe culori diferite
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 100, 200)
    edge_density = edges.mean()

    small = cv2.resize(img, (64, 64))
    pixels = small.reshape(-1, 3)
    unique_colors = len(np.unique(pixels, axis=0))

    # Heuristica simpla dar eficienta
    if edge_density > 0.15 and unique_colors > 1500:
        return False

    return True

# EXTRAGERE LOGO DIN HTML

def extract_logo(domain):
    """
    Incearca sa extraga logo-ul unui site folosind urmatoarea ordine:
    1) og:image
    2) <img> cu nume de fisier sugestiv
    3) <img> cu heuristici HTML
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    urls = [f"https://{domain}", f"http://{domain}"]

    html, base_url = None, None

    # Incercam sa descarcam HTML-ul paginii
    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=TIMEOUT)
            if r.status_code < 400:
                html = r.text
                base_url = r.url
                break
        except Exception:
            continue

    if html is None:
        return None, "site_unreachable"

    soup = BeautifulSoup(html, "html.parser")

    # 1) og:image (prioritar)
    og = soup.find("meta", property="og:image")
    if og and og.get("content"):
        try:
            img = download_image(urljoin(base_url, og["content"]))
            cv2.imwrite(f"{LOGO_DIR}/{domain}.png", img)
            return img, "ok_og_image"
        except Exception:
            pass

    # 2) imagini cu nume de fisier sugestiv
    for img_tag in soup.find_all("img"):
        src = img_tag.get("src")
        if not src:
            continue

        if looks_like_logo_filename(src):
            try:
                img = download_image(urljoin(base_url, src))
                cv2.imwrite(f"{LOGO_DIR}/{domain}.png", img)
                return img, "ok_img_filename"
            except Exception:
                pass

    # 3) fallback: heuristici HTML
    best_src, best_score = None, -1
    for img_tag in soup.find_all("img"):
        src = img_tag.get("src")
        if not src:
            continue

        score = 0
        attrs = " ".join(str(v).lower() for v in img_tag.attrs.values())
        if "logo" in attrs:
            score += 2
        if img_tag.parent and img_tag.parent.name in ("a", "header", "nav"):
            score += 1

        if score > best_score:
            best_score, best_src = score, src

    if best_src:
        try:
            img = download_image(urljoin(base_url, best_src))
            cv2.imwrite(f"{LOGO_DIR}/{domain}.png", img)
            return img, "ok_img_tag"
        except Exception:
            pass

    # Detectam SVG inline, dar nu il procesam
    if soup.find("svg"):
        return None, "logo_inline_svg"

    return None, "logo_not_found"

# FINGERPRINT SI SIMILARITATE

def fingerprint(img):
    """
    Creeaza un fingerprint vizual pentru un logo:
    - pHash pentru structura
    - histograma HSV pentru culori
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ph = imagehash.phash(Image.fromarray(gray))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    return ph, hist, gray


def hash_similarity(a, b):
    return 1 - (a - b) / len(a.hash)


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)


def similarity(f1, f2):
    """
    Calculeaza similaritatea intre doua logo-uri:
    - mai intai pHash + culoare
    - apoi SSIM doar daca scorul initial este mare
    """
    ph1, h1, g1 = f1
    ph2, h2, g2 = f2

    base = (
        0.6 * hash_similarity(ph1, ph2) +
        0.4 * cosine_similarity(h1, h2)
    )

    if base < BASE_THRESHOLD:
        return base

    return 0.85 * base + 0.15 * ssim(g1, g2)

# PROCESARE PARALELE

def process_domain(domain):
    """
    Proceseaza un domeniu:
    - extrage logo-ul
    - aplica filtrul logo-likeness
    - calculeaza fingerprint-ul
    """
    img, reason = extract_logo(domain)

    if img is not None:
        if not is_likely_logo(img):
            return domain, None, "not_logo_image"
        return domain, fingerprint(img), None

    return domain, None, reason

# MAIN

def main():
    start = time.time()

    df = pd.read_parquet(PARQUET_PATH)
    domains = df["domain"].tolist()

    features = {}
    failures = {}

    print("Extracting logos...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(process_domain, d) for d in domains]
        for f in tqdm(as_completed(futures), total=len(futures)):
            domain, data, reason = f.result()
            if data:
                features[domain] = data
            else:
                failures[domain] = reason

    # Salvam domeniile esuate
    with open(FAILED_LOG_PATH, "w", encoding="utf-8") as f:
        for d, r in failures.items():
            f.write(f"{d}\t{r}\n")

    print(f"Logos extracted: {len(features)} / {len(domains)}")

    # CLUSTERING (UNION-FIND)

    domains_ok = list(features.keys())
    parent = {d: d for d in domains_ok}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    print("Clustering logos...")
    n = len(domains_ok)
    for i in tqdm(range(n)):
        d1 = domains_ok[i]
        f1 = features[d1]
        ph1 = f1[0]

        for j in range(i + 1, n):
            d2 = domains_ok[j]
            f2 = features[d2]

            if (ph1 - f2[0]) > PHASH_MAX_BITS:
                continue

            if similarity(f1, f2) >= SIM_THRESHOLD:
                union(d1, d2)

    groups = {}
    for d in domains_ok:
        root = find(d)
        groups.setdefault(root, []).append(d)

    output = []
    for i, g in enumerate(groups.values(), 1):
        output.append({
            "group_id": i,
            "size": len(g),
            "domains": sorted(g)
        })

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    # HTML CU GRUPURI RANDOM

    eligible = [g for g in output if g["size"] >= MIN_GROUP_SIZE]
    random_groups = random.sample(eligible, min(RANDOM_GROUPS, len(eligible)))

    html = ["<html><body><h1>Random Logo Groups</h1>"]
    html.append("<p>Grupuri selectate aleator pentru validare vizuala.</p>")

    for g in random_groups:
        html.append(f"<h2>Group {g['group_id']} (size {g['size']})</h2>")
        html.append("<div style='display:grid;grid-template-columns:repeat(auto-fill,120px);gap:10px'>")

        for d in g["domains"][:MAX_LOGOS_PER_GROUP]:
            p = f"{LOGO_DIR}/{d}.png"
            if os.path.exists(p):
                html.append(
                    f"<div style='font-size:11px;text-align:center'>"
                    f"<img src='{p}' width='120'><br>{d}</div>"
                )

        html.append("</div><br>")

    html.append("</body></html>")

    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write("\n".join(html))

    print(f"Groups found: {len(output)}")
    print(f"Runtime: {(time.time() - start) / 60:.2f} minutes")


if __name__ == "__main__":
    main()
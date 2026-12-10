"""Crée une copie de C'lazon avec vignettes intégrées. Usage : python3 preparer_photos.py"""
import base64
import concurrent.futures
import json
import re
import sys
import urllib.request
from pathlib import Path

folder = Path(__file__).resolve().parent
candidates = sorted(folder.glob('*.html'), key=lambda p: p.stat().st_mtime, reverse=True)
for path in ([Path(sys.argv[1])] if len(sys.argv)>1 else candidates):
    if path.name in ('Clazon_hors_ligne.html', 'clazon_template.html'):
        continue
    text = path.read_text(encoding='utf-8')
    match = re.search(r'<script type="application/json" id="catalog">(.*?)</script>', text, re.S)
    if match and "C'lazon" in text:
        break
else:
    sys.exit("Place le HTML de C'lazon dans le même dossier que ce script, puis relance.")
rows = json.loads(match[1])
picks = rows[:60]
def download(row):
    urls = [row[4], *(row[5] if len(row)>5 else [])]
    for url in dict.fromkeys(urls):
        if not url or not url.startswith(('https://m.media-amazon.com/', 'https://images-na.ssl-images-amazon.com/')):
            continue
        try:
            request = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(request, timeout=6) as response:
                data = response.read(4000001)
            if data.startswith(b'\xff\xd8'): mime = 'image/jpeg'
            elif data.startswith(b'\x89PNG'): mime = 'image/png'
            elif data.startswith(b'RIFF') and data[8:12]==b'WEBP': mime = 'image/webp'
            else: continue
            if len(data)>4000000: continue
            row[4]='data:'+mime+';base64,'+base64.b64encode(data).decode('ascii')
            return True
        except (OSError,ValueError):
            continue
    return False
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    ok=sum(pool.map(download,picks))
if not ok:
    sys.exit("Aucune photo reçue. Vérifie que le réseau autorise m.media-amazon.com, puis réessaie.")
out=folder/'Clazon_hors_ligne.html'
out.write_text(text[:match.start(1)]+json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')+text[match.end(1):],encoding='utf-8')
print(f'{ok}/{len(picks)} photos intégrées. Ouvre {out}')

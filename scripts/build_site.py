# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
# License: LGPL-3.0
"""Assemble le site : insère site/data/site_data.json dans site/template.html → site/data/index.html.

Le résultat est un seul fichier HTML autonome (aucune dépendance externe, fonctionne hors ligne).
Il contient de courts extraits de discours : il reste dans site/data/ (exclu de git).

Usage : python scripts/build_site.py [--data site/data/site_data.json] [--out site/data/index.html]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PLACEHOLDER = "/*__SITE_DATA__*/null"


def build(template: Path, data: Path, out: Path) -> Path:
    """Remplace le marqueur du gabarit par le JSON (échappé pour une balise <script>)."""
    html = template.read_text(encoding="utf-8")
    if PLACEHOLDER not in html:
        raise ValueError(f"marqueur {PLACEHOLDER} absent de {template}")
    payload = json.dumps(json.loads(data.read_text(encoding="utf-8")), ensure_ascii=False)
    payload = payload.replace("</", "<\\/")  # évite de fermer la balise <script> par accident
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace(PLACEHOLDER, payload), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path, default=Path("site/template.html"))
    ap.add_argument("--data", type=Path, default=Path("site/data/site_data.json"))
    ap.add_argument("--out", type=Path, default=Path("site/data/index.html"))
    a = ap.parse_args()
    p = build(a.template, a.data, a.out)
    print(f"écrit {p} ({p.stat().st_size / 1e6:.2f} Mo)")

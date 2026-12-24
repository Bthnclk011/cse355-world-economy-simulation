"""Turn the Natural Earth 1:110m country borders (public domain) into SVG paths, Equal Earth projection.

Only needed to rebuild demo/map_paths.json. Source file, 839 KB:
https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson

Usage: python demo/make_map.py <ne_110m_admin_0_countries.geojson>
"""
import json, math, sys
from pathlib import Path

WIDTH, TOP = 1000, 83.7
A = (1.340264, -0.081106, 0.000893, 0.003796)
SCALE = WIDTH / (2 * 2.7066299)
SHORT = {"People's Republic of China": "China", "United States of America": "United States", "Democratic Republic of the Congo": "DR Congo"}


def raw(lon, lat):
    t = math.asin(math.sqrt(3) / 2 * math.sin(math.radians(lat))); lam = math.radians(lon)
    x = 2 * math.sqrt(3) * lam * math.cos(t) / (3 * (9 * A[3] * t**8 + 7 * A[2] * t**6 + 3 * A[1] * t**2 + A[0]))
    return x, A[3] * t**9 + A[2] * t**7 + A[1] * t**3 + A[0] * t


Y0 = raw(0, TOP)[1]


def project(lon, lat):
    x, y = raw(lon, lat)
    return round(WIDTH / 2 + SCALE * x, 1), round(SCALE * (Y0 - y), 1)


def path(rings):
    out = []
    for ring in rings:
        pts = [project(*p[:2]) for p in ring]; keep = [pts[0]] + [q for p, q in zip(pts, pts[1:]) if p != q]
        if len(keep) > 3: out.append("M" + "L".join(f"{x:g} {y:g}" for x, y in keep[:-1]) + "Z")
    return "".join(out)


if __name__ == "__main__":
    shapes, land = [], json.load(open(sys.argv[1], encoding="utf-8"))["features"]
    parts = {id(f): [f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else list(f["geometry"]["coordinates"]) for f in land}
    # Natural Earth draws Crimea with Russia. Move it to Ukraine, as in the UN recognised borders.
    rus, ukr = (next(parts[id(f)] for f in land if f["properties"]["ISO_A3_EH"] == c) for c in ("RUS", "UKR"))
    crimea = [q for q in rus if all(32 < p[0] < 37 and 44 < p[1] < 46.5 for p in q[0])]
    assert len(crimea) == 1; rus.remove(crimea[0]); ukr.append(crimea[0])
    for f in land:
        p, polys = f["properties"], parts[id(f)]
        if p["ISO_A3_EH"] == "ATA": continue
        shapes.append({"c": p["ISO_A3_EH"], "n": SHORT.get(p["NAME_EN"], p["NAME_EN"]), "d": "".join(path(poly) for poly in polys)})
    target = Path(__file__).with_name("map_paths.json")
    target.write_text(json.dumps(shapes, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(len(shapes), "shapes ->", target.name, target.stat().st_size // 1024, "KB")

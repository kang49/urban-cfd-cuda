"""
Fetch all 3D buildings (CBD towers + suburban houses) in a 5.0 x 4.0 km Greater Melbourne
bounding box from OpenStreetMap Overpass API, export `melb_buildings.json` for Three.js,
and rasterize into a 1000 x 800 (5 m resolution) uint16 heightmap (`melb_heightmap.bin`)
for GPU Immersed Boundary Method (IBM) CFD.
"""
import urllib.request, urllib.parse, json, math, os
from array import array

LAT_MIN, LON_MIN, LAT_MAX, LON_MAX = -37.832, 144.935, -37.796, 144.992
SIZE_X, SIZE_Y = 5000.0, 4000.0
NX, NY = 1000, 800
DX, DY = SIZE_X / NX, SIZE_Y / NY

ENDPOINTS = [
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
]

def parse_height(tags):
    h = tags.get("height") or tags.get("building:height")
    if h:
        try:
            return max(3.0, min(330.0, float(str(h).lower().replace("m", "").strip().split()[0])))
        except Exception:
            pass
    lv = tags.get("building:levels")
    if lv:
        try:
            return max(3.0, min(330.0, float(str(lv).split(";")[0]) * 3.5))
        except Exception:
            pass
    btype = tags.get("building", "yes")
    if btype in ("house", "detached", "semidetached_house", "terrace", "bungalow", "residential"):
        return 6.5
    if btype in ("apartments", "commercial", "office"):
        return 18.0
    if btype in ("garage", "shed", "roof"):
        return 3.5
    return 8.5

def main():
    query = f"[out:json][timeout:60];(way[\"building\"]({LAT_MIN},{LON_MIN},{LAT_MAX},{LON_MAX}););out body;>;out skel qt;"
    data = urllib.parse.urlencode({"data": query}).encode("utf-8")
    raw = None
    for ep in ENDPOINTS:
        try:
            req = urllib.request.Request(ep, data=data, headers={"User-Agent": "PiToL40SCFD/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as e:
            print(f"Mirror failed ({ep}): {e}")
    if not raw:
        raise SystemExit("All Overpass mirrors failed.")

    nodes = {el["id"]: (el["lat"], el["lon"]) for el in raw["elements"] if el["type"] == "node"}
    ways = [el for el in raw["elements"] if el["type"] == "way" and "nodes" in el]

    buildings = []
    hmap = array("H", [0]) * (NX * NY)
    for w in ways:
        h = parse_height(w.get("tags", {}))
        pts = []
        for nid in w["nodes"]:
            if nid in nodes:
                la, lo = nodes[nid]
                x = (lo - LON_MIN) / (LON_MAX - LON_MIN) * SIZE_X
                y = (la - LAT_MIN) / (LAT_MAX - LAT_MIN) * SIZE_Y
                pts.append([round(x, 1), round(y, 1)])
        if len(pts) < 3:
            continue
        buildings.append({"h": round(h, 1), "p": pts})

        hi = max(1, min(65000, int(round(h))))
        xs = [p[0] / DX for p in pts]
        ys = [p[1] / DY for p in pts]
        ix0, ix1 = max(0, int(math.floor(min(xs)))), min(NX - 1, int(math.ceil(max(xs))))
        iy0, iy1 = max(0, int(math.floor(min(ys)))), min(NY - 1, int(math.ceil(max(ys))))
        n = len(pts)
        filled = False
        for ix in range(ix0, ix1 + 1):
            gx, base = ix + 0.5, ix * NY
            for iy in range(iy0, iy1 + 1):
                gy, inside, j = iy + 0.5, False, n - 1
                for i in range(n):
                    yi, yj = ys[i], ys[j]
                    if (yi > gy) != (yj > gy) and gx < (xs[j] - xs[i]) * (gy - yi) / (yj - yi) + xs[i]:
                        inside = not inside
                    j = i
                if inside:
                    if hi > hmap[base + iy]:
                        hmap[base + iy] = hi
                    filled = True
        if not filled:
            cx, cy = min(NX - 1, max(0, int(sum(xs) / n))), min(NY - 1, max(0, int(sum(ys) / n)))
            if hi > hmap[cx * NY + cy]:
                hmap[cx * NY + cy] = hi

    with open("melb_buildings.json", "w") as f:
        json.dump({"bounds": [[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]], "size_m": [SIZE_X, SIZE_Y, 350], "buildings": buildings}, f, separators=(",", ":"))
    with open("melb_heightmap.bin", "wb") as f:
        hmap.tofile(f)
    print(f"Exported {len(buildings)} buildings -> melb_buildings.json + melb_heightmap.bin ({len(hmap)*2/1048576:.2f} MB)")

if __name__ == "__main__":
    main()

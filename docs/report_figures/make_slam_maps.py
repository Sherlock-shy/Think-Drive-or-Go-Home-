"""Fig. 2 of the report: two SLAM maps saved at the end of Gazebo runs (map.pgm + map.yaml of
slam_toolbox, saved with map_saver_cli). Standard library only.

Run from the repository root:  python docs/report_figures/make_slam_maps.py
Writes slam_maps.svg here. The PNG in the report is this SVG rendered at 7 pixels per point.
"""
import re, zlib, struct, base64, os
G = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments", "results", "gazebo", "runs") + "/"
PANELS = [
    dict(tag="(a)", run="house/c4_small_r2", target=("mug", 11.45, -6.90), outline=None, label_left=True),
    # building 1005 is 20 m x 16 m; the robot started at (1.25, 7.75) in it, and the map frame starts at the robot
    dict(tag="(b)", run="buildings/c_b1005_small_r1", target=("towel", 2.00, -4.50), outline=(-1.25, -7.75, 18.75, 8.25)),
]
def read_map(run):
    y = open(G + run + "/map.yaml").read()
    res = float(re.search(r"resolution:\s*([\d.]+)", y).group(1))
    ox, oy = [float(v) for v in re.search(r"origin:\s*\[([^\]]+)\]", y).group(1).split(",")[:2]]
    d = open(G + run + "/map.pgm", "rb").read()
    m = re.match(rb"P5\s+(?:#[^\n]*\n)*\s*(\d+)\s+(\d+)\s+(\d+)\s", d)
    w, h = int(m.group(1)), int(m.group(2)); px = d[m.end():]
    assert len(px) == w * h
    return res, ox, oy, w, h, px
def png(w, h, px):
    pal = {254: 255, 0: 0, 205: 190}          # free white, wall black, never seen grey
    rows = b"".join(b"\x00" + bytes(pal.get(v, 190) for v in px[r * w:(r + 1) * w]) for r in range(h))
    def chunk(t, b): return struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")
maps = [read_map(p["run"]) for p in PANELS]
ext = []                                      # each panel's extent in metres: x0, y0, x1, y1
for p, (res, ox, oy, w, h, px) in zip(PANELS, maps):
    x0, y0, x1, y1 = ox, oy, ox + w * res, oy + h * res
    if p["outline"]:
        a, b, c, d = p["outline"]; x0, y0, x1, y1 = min(x0, a), min(y0, b), max(x1, c), max(y1, d)
    ext.append((x0, y0, x1, y1))
W, GAP, PAD = 246.0, 7.0, 1.0
S = (W - GAP - 2 * PAD) / sum(e[2] - e[0] for e in ext)          # points per metre, the same in both panels
Hm = max(e[3] - e[1] for e in ext)
TOP = 1.0
H = TOP + Hm * S + PAD
o = ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 %.2f %.2f" width="%.2fpt" height="%.2fpt" font-family="Times New Roman, Liberation Serif, serif">' % (W, H, W, H),
     '<rect width="100%" height="100%" fill="#fff"/>']
left = PAD
for p, (res, ox, oy, w, h, px), (x0, y0, x1, y1) in zip(PANELS, maps, ext):
    X = lambda x: left + (x - x0) * S
    Y = lambda y: TOP + (y1 - y) * S
    o.append('<image x="%.2f" y="%.2f" width="%.2f" height="%.2f" preserveAspectRatio="none" style="image-rendering:pixelated" xlink:href="data:image/png;base64,%s"/>'
             % (X(ox), Y(oy + h * res), w * res * S, h * res * S, base64.b64encode(png(w, h, px)).decode()))
    o.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="none" stroke="#000" stroke-width="0.4"/>' % (X(ox), Y(oy + h * res), w * res * S, h * res * S))
    if p["outline"]:
        a, b, c, d = p["outline"]
        o.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="none" stroke="#000" stroke-width="0.6" stroke-dasharray="2.4 1.6"/>' % (X(a), Y(d), (c - a) * S, (d - b) * S))
    # dock at (0, 0)
    o.append('<rect x="%.2f" y="%.2f" width="4.4" height="4.4" fill="#d00000" stroke="#fff" stroke-width="0.5"/>' % (X(0) - 2.2, Y(0) - 2.2))
    o.append('<text x="%.2f" y="%.2f" font-size="7.6" paint-order="stroke" stroke="#fff" stroke-width="1.8">dock</text>' % (X(0) + 3.4, Y(0) + 2.6))
    name, tx, ty = p["target"]
    o.append('<path d="M%.2f %.2f l4 4 m0 -4 l-4 4" stroke="#000" stroke-width="1.0" fill="none"/>' % (X(tx) - 2, Y(ty) - 2))
    if p.get("label_left"):
        o.append('<text x="%.2f" y="%.2f" font-size="7.6" text-anchor="end" paint-order="stroke" stroke="#fff" stroke-width="1.8">%s</text>' % (X(tx) - 3.2, Y(ty) + 2.6, name))
    else:
        o.append('<text x="%.2f" y="%.2f" font-size="7.6" paint-order="stroke" stroke="#fff" stroke-width="1.8">%s</text>' % (X(tx) + 3.6, Y(ty) + 2.6, name))
    p["bottom"] = Y(y0); p["left"] = left
    # the panel's tag: under the house map (free space there), inside the building's outline (never-seen area)
    tx0 = left + 4.5 if p["outline"] else X(ox) + 2.0
    o.append('<text x="%.2f" y="%.2f" font-size="8.2" paint-order="stroke" stroke="#fff" stroke-width="2.0">%s</text>' % (tx0, TOP + 9.0, p["tag"]))
    left += (x1 - x0) * S + GAP
# scale bar (5 m) in the free space under panel (a)
bx, by = PANELS[0]["left"] + 22, PANELS[0]["bottom"] + 9
o.append('<path d="M%.2f %.2f v-3 v3 h%.2f v-3" stroke="#000" stroke-width="0.8" fill="none"/>' % (bx, by, 5 * S))
o.append('<text x="%.2f" y="%.2f" font-size="7.6" text-anchor="middle">5 m (both panels)</text>' % (bx + 2.5 * S, by + 8.5))
o.append('</svg>')
here = os.path.dirname(os.path.abspath(__file__))
open(os.path.join(here, "slam_maps.svg"), "w").write("\n".join(o))
print("written:", os.path.join(here, "slam_maps.svg"))
print("# points per metre %.3f; figure %.1f x %.1f pt; extents %s" % (S, W, H, ext))

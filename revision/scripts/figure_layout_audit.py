"""Layout audit of a matplotlib figure as it is written to PDF.

The figure is saved to an in-memory PDF exactly as Book.save does (bbox_inches="tight"); during that save every drawn Text, Line2D,
Collection and Patch records its display geometry with the PDF renderer (72-dpi hinted text metrics, the ones the PDF actually uses;
a screen canvas at another dpi gives different text heights). Findings:
  text-text     two text boxes overlap;
  text-artist   a text box crosses a line, marker, scatter point, polygon edge, the edge of a filled patch, a spine, a gridline or an arrow
                (artists drawn before a filled patch that wholly contains the text are hidden by it, e.g. gridlines under a bar label);
  occluded      a text partly covered by the background of an axes drawn after it;
  legend-axes   a legend box running into another axes.
Text boxes are shrunk by TOL_MM (font boxes include descent and leading). Clipping is respected."""
import functools
import io

import numpy as np
import matplotlib
from matplotlib.text import Text, Annotation
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.collections import Collection, PathCollection
from matplotlib.spines import Spine
from matplotlib.legend import Legend
from matplotlib.transforms import Bbox

TOL_MM = (0.10, 0.25)
_REC = None


def _frozen(bb):
    return None if bb is None else Bbox(np.array(bb.get_points(), float))


def _segs(v):
    v = np.asarray(v, float)
    return np.stack([v[:-1], v[1:]], axis=1) if len(v) > 1 else np.empty((0, 2, 2))


def _path_segments(path, trans):
    out = [_segs(p) for p in path.to_polygons(trans, closed_only=False)]
    return np.concatenate(out) if out else np.empty((0, 2, 2))


def _capture(a, renderer):
    g = _capture_raw(a, renderer)
    if g is None:
        return None
    f_ = a.figure if a.figure is not None else (a.axes.figure if getattr(a, 'axes', None) is not None else None)
    s = 72.0 / f_.dpi if f_ is not None else 1.0     # rasterised layers are drawn at the raster dpi: bring everything to the 72-dpi PDF space
    if s != 1.0:
        for k in ("bb", "clip"):
            if g.get(k) is not None:
                g[k] = Bbox(g[k].get_points() * s)
        for k in ("P", "S", "rad"):
            if k in g:
                g[k] = np.asarray(g[k]) * s
    return g


def _capture_raw(a, renderer):
    g = {"art": a, "axes": getattr(a, "axes", None), "clip": _frozen(a.get_clip_box()) if a.get_clip_on() else None}
    p2p = renderer.points_to_pixels(1.0)
    if isinstance(a, Text):
        if not a.get_text().strip():
            return None
        g.update(type="text", bb=_frozen(a.get_window_extent(renderer)), text=a.get_text(),
                 own={id(x) for x in (a.get_bbox_patch(), getattr(a, "arrow_patch", None)) if x is not None},
                 halo=bool(a.get_bbox_patch() is not None or a.get_path_effects()))
    elif isinstance(a, Legend):
        g.update(type="legend", bb=_frozen(a.get_window_extent(renderer)))
    elif isinstance(a, Line2D):
        xy = a.get_xydata()
        if len(xy) == 0:
            return None
        ls = a.get_linestyle() not in ("None", "", " ", "none"); mk = a.get_marker() not in ("None", "", " ", None, "none")
        g.update(type="line", P=a.get_transform().transform(xy), ls=ls, mk=mk, rad=a.get_markersize() * p2p / 2,
                 grid=bool(a.axes is not None and (a in a.axes.get_xgridlines() or a in a.axes.get_ygridlines())))
    elif isinstance(a, PathCollection):
        offs = np.asarray(a.get_offsets())
        if len(offs) == 0:
            return None
        sz = np.atleast_1d(a.get_sizes()).astype(float)
        sz = sz if len(sz) == len(offs) else np.full(len(offs), sz.max())
        g.update(type="points", P=a.get_offset_transform().transform(offs), rad=np.sqrt(sz) * p2p / 2)
    elif isinstance(a, Collection):
        tr = a.get_transform(); S = [_path_segments(p, tr) for p in a.get_paths()]
        g.update(type="segments", S=np.concatenate(S) if S else np.empty((0, 2, 2)), name=type(a).__name__)
    elif isinstance(a, Patch):
        fc = a.get_facecolor()
        g.update(type="patch", bb=_frozen(a.get_window_extent(renderer)), S=_path_segments(a.get_path(), a.get_transform()),
                 filled=bool(a.get_fill() and fc[3] > 0 and not isinstance(a, Spine)), name=type(a).__name__,
                 bg_of=next((ax for ax in a.figure.axes if ax.patch is a), None) if a.figure is not None else None,
                 figbg=a.figure is not None and a is a.figure.patch)
    else:
        return None
    return g


_PATCHED = False


def _patch():
    global _PATCHED
    if _PATCHED:
        return
    classes = set()
    for base in (Text, Line2D, Collection, Patch, Legend):
        stack = [base]
        while stack:
            c = stack.pop(); classes.add(c); stack.extend(c.__subclasses__())
    for c in classes:
        if "draw" not in c.__dict__:
            continue
        orig = c.__dict__["draw"]

        @functools.wraps(orig)                                     # keeps _supports_rasterization (rasterised layers stay rasterised)
        def draw(self, renderer, *a, _orig=orig, **k):
            r = _orig(self, renderer, *a, **k)
            if _REC is not None and self.get_visible() and id(self) not in _REC["seen"]:
                _REC["seen"].add(id(self))
                try:
                    g = _capture(self, renderer)
                except Exception as e:  # noqa: BLE001
                    g = {"type": "error", "art": self, "err": repr(e)}
                if g is not None:
                    g["i"] = len(_REC["items"]); _REC["items"].append(g); _REC["dpi"] = 72.0
            return r
        c.draw = draw
    _PATCHED = True


def _seg_hits(S, bb):
    if len(S) == 0:
        return 0
    S = S[np.isfinite(S).all(axis=(1, 2))]
    x0, y0, x1, y1 = S[:, 0, 0], S[:, 0, 1], S[:, 1, 0], S[:, 1, 1]
    dx, dy = x1 - x0, y1 - y0
    t0 = np.zeros(len(S)); t1 = np.ones(len(S)); ok = np.ones(len(S), bool)
    for p, q in ((-dx, x0 - bb.x0), (dx, bb.x1 - x0), (-dy, y0 - bb.y0), (dy, bb.y1 - y0)):
        zero = p == 0
        ok &= ~(zero & (q < 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(zero, np.nan, q / np.where(zero, 1, p))
        t0 = np.where((p < 0) & ~zero, np.maximum(t0, t), t0); t1 = np.where((p > 0) & ~zero, np.minimum(t1, t), t1)
    return int((ok & (t0 <= t1)).sum())


def _inter(bb, clip):
    if clip is None:
        return bb
    if not clip.overlaps(bb):
        return None
    return Bbox.from_extents(max(bb.x0, clip.x0), max(bb.y0, clip.y0), min(bb.x1, clip.x1), min(bb.y1, clip.y1))


def _contains(outer, inner):
    return outer.x0 <= inner.x0 and outer.x1 >= inner.x1 and outer.y0 <= inner.y0 and outer.y1 >= inner.y1


def audit(fig, pad_inches=0.03, tol_mm=TOL_MM):
    global _REC
    _patch()
    _REC = {"items": [], "seen": set(), "dpi": 72.0}
    fig.savefig(io.BytesIO(), format="pdf", bbox_inches="tight", pad_inches=pad_inches)
    items, dpi = _REC["items"], _REC["dpi"]; _REC = None
    grid_ids = {id(l_) for ax in fig.axes for l_ in ax.get_xgridlines() + ax.get_ygridlines()}   # gridlines carry no axes reference
    for g in items:
        if g["type"] == "line" and id(g["art"]) in grid_ids:
            g["grid"] = True
    px = dpi / 25.4
    axname = lambda ax: "" if ax is None else (ax.get_title(loc="left") or ax.get_label() or "unnamed axes")[:44]  # noqa: E731
    lab = lambda g: g["text"].replace("\n", " ")[:48]  # noqa: E731
    T = []
    for g in items:
        if g["type"] == "text":
            b = g["bb"]
            g["ib"] = Bbox.from_extents(b.x0 + tol_mm[0] * px, b.y0 + tol_mm[1] * px, b.x1 - tol_mm[0] * px, b.y1 - tol_mm[1] * px)
            T.append(g)
    F = [{"kind": "audit-error", "artist": type(g["art"]).__name__, "err": g["err"]} for g in items if g["type"] == "error"]
    for a in range(len(T)):
        for b in range(a + 1, len(T)):
            A, B = T[a]["ib"], T[b]["ib"]
            if A.overlaps(B):
                F.append({"kind": "text-text", "a": lab(T[a]), "b": lab(T[b]), "w_mm": round((min(A.x1, B.x1) - max(A.x0, B.x0)) / px, 2),
                          "h_mm": round((min(A.y1, B.y1) - max(A.y0, B.y0)) / px, 2)})
    for t in T:
        tb = t["ib"]
        # plates: filled patches wholly containing the text box (bars, cells); artists drawn before the last plate are hidden under it
        plates = [g["i"] for g in items if g["type"] == "patch" and g["filled"] and not g["figbg"] and g["bg_of"] is None
                  and g["i"] < t["i"] and _contains(g["bb"], t["bb"]) and g["axes"] is t["axes"]]
        floor = max(plates) if plates else -1
        hits = {}
        for g in items:
            if g is t or g["type"] in ("text", "legend", "error") or id(g["art"]) in t["own"] or g["i"] <= floor:
                continue
            bb = _inter(tb, g["clip"])
            if bb is None or bb.width <= 0 or bb.height <= 0:
                continue
            k = None
            if g["type"] == "patch":
                if g["figbg"] or g["i"] in plates:
                    continue
                if g["bg_of"] is not None:
                    if g["bg_of"] is not t["axes"] and g["i"] > t["i"] and g["filled"] and g["bb"].overlaps(bb):
                        k = f"occluded by the background of '{axname(g['bg_of'])}'"
                elif not g["bb"].overlaps(bb):
                    continue
                elif g["filled"] and not _contains(g["bb"], bb):
                    k = f"{g['name']} (text partly over it)"
                elif not g["filled"] and _seg_hits(g["S"], bb):
                    k = f"{g['name']} outline"
            elif g["type"] == "points":
                P, r = g["P"], g["rad"]
                n = int(((P[:, 0] + r > bb.x0) & (P[:, 0] - r < bb.x1) & (P[:, 1] + r > bb.y0) & (P[:, 1] - r < bb.y1)).sum())
                k = f"scatter points ({n})" if n else None
            elif g["type"] == "segments":
                n = _seg_hits(g["S"], bb); k = f"{g['name']} segments ({n})" if n else None
            elif g["type"] == "line":
                P = g["P"]
                if g["ls"] and _seg_hits(_segs(P), bb):
                    k = "gridline" if g["grid"] else "line"
                elif g["mk"] and ((P[:, 0] + g["rad"] > bb.x0) & (P[:, 0] - g["rad"] < bb.x1) & (P[:, 1] + g["rad"] > bb.y0) & (P[:, 1] - g["rad"] < bb.y1)).any():
                    k = "marker"
            if k:
                hits.setdefault(k, axname(g["axes"]))
        if hits:
            F.append({"kind": "text-artist", "text": lab(t), "axes": axname(t["axes"]), "hits": hits, "halo": t["halo"]})
    axes_bb = {}
    for g in items:
        if g["type"] == "patch" and g["bg_of"] is not None:
            axes_bb[id(g["bg_of"])] = (g["bg_of"], g["bb"])
    for g in items:
        if g["type"] == "legend":
            for ax, bb in axes_bb.values():
                if ax is not g["axes"] and bb.overlaps(g["bb"]):
                    F.append({"kind": "legend-axes", "legend_in": axname(g["axes"]), "other": axname(ax)})
    return F

#!/usr/bin/env python3
"""Detect a trading card (e.g. Pokemon card) in a photo, then crop and
perspective-correct it so the output image contains exactly the card,
upright (portrait). Upside down output is acceptable per spec, so no
top/bottom disambiguation is attempted.

Usage:
    python card_extractor.py input.jpg [more_inputs...] -o output_dir
"""

import argparse
import os
import sys

import cv2
import numpy as np

# Standard trading card is 63mm x 88mm  ->  aspect (short/long) ~ 0.716
CARD_ASPECT = 63.0 / 88.0
# Output size (portrait), same aspect as a real card
OUT_W, OUT_H = 734, 1024

DST_RECT = np.array([[0, 0], [OUT_W - 1, 0],
                     [OUT_W - 1, OUT_H - 1], [0, OUT_H - 1]],
                    dtype=np.float32)


# ----------------------------------------------------------------------------
# geometry helpers
# ----------------------------------------------------------------------------

def order_points_portrait(pts):
    """Order 4 points clockwise, rolled so the quad maps to a portrait
    rectangle (long card edges become the vertical output edges).

    Returns points in order: top-left, top-right, bottom-right, bottom-left
    of the *output* rectangle.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)

    # sort clockwise around centroid (y grows downward, so clockwise on
    # screen = increasing angle)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]

    # start from the point closest to "top-left" (smallest x+y) to keep the
    # result deterministic
    start = int(np.argmin(pts.sum(axis=1)))
    pts = np.roll(pts, -start, axis=0)

    # pts is now [p0, p1, p2, p3] clockwise with p0 ~ top-left.
    # Edge p0->p1 maps to the output's top edge. If that edge is the *long*
    # side of the card, roll by one so the long side becomes vertical.
    e_top = np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])
    e_side = np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])
    if e_top > e_side:
        pts = np.roll(pts, -1, axis=0)
    return pts


def expand_quad(pts, scale=1.04):
    """Expand quad slightly about its centroid so border pixels aren't lost."""
    c = pts.mean(axis=0)
    return (pts - c) * scale + c


def quad_metrics(cnt):
    """Return (area, rect_area, aspect, rectangularity) for a contour."""
    area = cv2.contourArea(cnt)
    rect = cv2.minAreaRect(cnt)
    (w, h) = rect[1]
    if w < 1 or h < 1:
        return area, 0.0, 0.0, 0.0
    rect_area = w * h
    aspect = min(w, h) / max(w, h)
    rectangularity = area / rect_area
    return area, rect_area, aspect, rectangularity


def _line_intersection(p1, d1, p2, d2):
    """Intersect two lines given as point + direction. Returns None if
    (near) parallel."""
    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float64)
    b = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=np.float64)
    det = np.linalg.det(A)
    if abs(det) < 1e-9:
        return None
    t = np.linalg.solve(A, b)[0]
    return np.array([p1[0] + t * d1[0], p1[1] + t * d1[1]], dtype=np.float32)


def refine_quad_by_line_fit(hull, quad):
    """Given a convex hull and a rough 4-corner quad, assign hull points to
    the nearest quad side, least-squares fit a line per side, and intersect
    adjacent lines to obtain sub-pixel corners. Falls back to the rough quad
    if anything degenerates."""
    hp = hull.reshape(-1, 2).astype(np.float64)
    q = quad.reshape(4, 2).astype(np.float64)

    # distance from each hull point to each side segment's infinite line
    sides = [(q[i], q[(i + 1) % 4]) for i in range(4)]
    assign = [[] for _ in range(4)]
    for p in hp:
        best_i, best_d = -1, 1e18
        for i, (a, b) in enumerate(sides):
            ab = b - a
            L = np.linalg.norm(ab)
            if L < 1e-6:
                continue
            ap = p - a
            d = abs(ab[0] * ap[1] - ab[1] * ap[0]) / L  # 2-D cross product
            # only consider sides where p projects near the segment
            t = np.dot(p - a, ab) / (L * L)
            if -0.15 <= t <= 1.15 and d < best_d:
                best_d, best_i = d, i
        if best_i >= 0 and best_d < 0.05 * max(
                np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])):
            assign[best_i].append(p)

    lines = []
    for i in range(4):
        pts = np.asarray(assign[i], dtype=np.float32)
        if len(pts) < 2:
            a, b = sides[i]
            d = b - a
            n = np.linalg.norm(d)
            if n < 1e-6:
                return quad
            lines.append((a, d / n))
            continue
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))

    corners = []
    for i in range(4):
        p = _line_intersection(lines[i - 1][0], lines[i - 1][1],
                               lines[i][0], lines[i][1])
        if p is None:
            return quad
        corners.append(p)
    refined = np.array(corners, dtype=np.float32)

    # sanity: refined corners must stay close to the rough ones
    if np.any(np.linalg.norm(refined - quad.astype(np.float32), axis=1) >
              0.08 * max(np.linalg.norm(q[1] - q[0]),
                         np.linalg.norm(q[2] - q[1]))):
        return quad
    return refined


def contour_to_quad(cnt):
    """Fit a 4-point polygon to a contour. Returns (4,2) float32 or None."""
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(cnt)).astype(np.float32)
    return refine_quad_by_line_fit(hull, quad)


# ----------------------------------------------------------------------------
# candidate detection
# ----------------------------------------------------------------------------

def _closed_edges(edge_map):
    e = cv2.dilate(edge_map, np.ones((5, 5), np.uint8), iterations=2)
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    # shrink back a little so background noise fused to the outline detaches
    # (a full un-dilate would fragment the region again)
    return cv2.erode(e, np.ones((5, 5), np.uint8), iterations=1)


def candidate_masks(bgr):
    """Yield (mask, cleanup_open) pairs from several segmentation
    strategies. The card is unknown-colored on an unknown background, so we
    try edges, gray/HSV thresholds and adaptive thresholds and let the
    scorer decide. cleanup_open=False marks masks whose structures are too
    thin to survive an extra opening (the edge-cut masks).
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 1) auto-threshold edge map, closed into solid regions
    v = np.median(blur)
    lo = int(max(0, 0.66 * v))
    hi = int(min(255, 1.33 * v) + 30)
    yield _closed_edges(cv2.Canny(blur, lo, hi)), True

    # 2) low-threshold edge map (picks up glare-washed, low-contrast borders)
    yield _closed_edges(cv2.Canny(blur, 25, 80)), True

    # 3) Otsu on gray, both polarities
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield otsu, True
    yield cv2.bitwise_not(otsu), True

    # 4) Otsu on saturation (colorful card vs. plain background, either way)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, sat_t = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield sat_t, True
    yield cv2.bitwise_not(sat_t), True

    # 5) Otsu on value channel, both polarities (dark card / bright bg etc.)
    val = cv2.GaussianBlur(hsv[:, :, 2], (5, 5), 0)
    _, val_t = cv2.threshold(val, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield val_t, True
    yield cv2.bitwise_not(val_t), True

    # 6) strongly opened threshold masks: severs bridges where the card
    # touches another bright/dark object (a strap, another card, a fold),
    # which otherwise fuses the card with the background into one component
    for m in (otsu, cv2.bitwise_not(otsu), val_t, cv2.bitwise_not(val_t)):
        for k in (21, 35):
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            yield cv2.morphologyEx(m, cv2.MORPH_OPEN, ker), True

    # 7) threshold masks with edge pixels cut out: when glare smears the
    # card's brightness into the background, the printed border line still
    # shows in the edge map — removing it severs the region along the true
    # card boundary
    ecut = cv2.bitwise_not(
        cv2.dilate(cv2.Canny(blur, 40, 120), np.ones((3, 3), np.uint8)))
    for m in (otsu, cv2.bitwise_not(otsu), val_t, cv2.bitwise_not(val_t)):
        yield cv2.bitwise_and(m, ecut), False

    # 6) adaptive threshold (handles uneven lighting), both polarities
    adap = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, 51, 4)
    adap = cv2.morphologyEx(adap, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    yield adap, False
    yield cv2.bitwise_not(adap), False


def find_quads_by_lines(bgr, max_frac=0.90):
    """Detect card-like quadrilaterals from straight border lines. Works
    when region segmentation fails (e.g. glare fuses the card with the
    background) because the card's four printed border edges stay crisp.

    Returns a list of (quad(4,2) float32, support) where support is the
    fraction of the quad perimeter backed by image edges.
    """
    ih, iw = bgr.shape[:2]
    img_area = float(ih * iw)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    edges_dil = cv2.dilate(edges, np.ones((5, 5), np.uint8))

    min_dim = min(ih, iw)
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=60,
                           minLineLength=int(min_dim * 0.12),
                           maxLineGap=10)
    if segs is None:
        return []
    segs = segs.reshape(-1, 4).astype(np.float64)

    # merge collinear segments into lines binned by (angle, offset)
    bins = {}
    for x1, y1, x2, y2 in segs:
        dx, dy = x2 - x1, y2 - y1
        length = np.hypot(dx, dy)
        if length < 1:
            continue
        theta = np.arctan2(dy, dx) % np.pi
        n = np.array([-np.sin(theta), np.cos(theta)])
        rho = 0.5 * (x1 + x2) * n[0] + 0.5 * (y1 + y2) * n[1]
        key = (int(theta / 0.06), int(rho / 12))
        e = bins.setdefault(key, {"len": 0.0, "pts": []})
        e["len"] += length
        e["pts"] += [(x1, y1), (x2, y2)]

    lines = []
    for e in sorted(bins.values(), key=lambda e: -e["len"])[:24]:
        pts = np.array(e["pts"], np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        theta = np.arctan2(vy, vx) % np.pi
        lines.append({"p": np.array([x0, y0]), "d": np.array([vx, vy]),
                      "theta": theta, "len": e["len"]})

    def ang_diff(a, b):
        d = abs(a - b) % np.pi
        return min(d, np.pi - d)

    # candidate opposite-side pairs: similar angle, well separated
    def side_pairs():
        out = []
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                li, lj = lines[i], lines[j]
                if ang_diff(li["theta"], lj["theta"]) > 0.30:
                    continue
                n = np.array([-np.sin(li["theta"]), np.cos(li["theta"])])
                sep = abs(np.dot(lj["p"] - li["p"], n))
                if sep < min_dim * 0.12:
                    continue
                out.append((i, j, li["theta"]))
        return out

    pairs = side_pairs()
    results = []
    perim_samples = 25
    for ai in range(len(pairs)):
        a1, a2, ta = pairs[ai]
        for bi in range(len(pairs)):
            b1, b2, tb = pairs[bi]
            if len({a1, a2, b1, b2}) != 4:
                continue
            if ang_diff(ta, tb) < np.pi / 3:   # sides must be near-orthogonal
                continue
            corners = []
            ok = True
            for u in (a1, a2):
                for v in (b1, b2):
                    p = _line_intersection(lines[u]["p"], lines[u]["d"],
                                           lines[v]["p"], lines[v]["d"])
                    if p is None or not (-0.2 * iw <= p[0] <= 1.2 * iw
                                         and -0.2 * ih <= p[1] <= 1.2 * ih):
                        ok = False
                        break
                    corners.append(p)
                if not ok:
                    break
            if not ok:
                continue
            # order: corners are [a1b1, a1b2, a2b1, a2b2] -> quad order
            quad = np.array([corners[0], corners[1], corners[3], corners[2]],
                            dtype=np.float32)
            area = cv2.contourArea(quad.reshape(-1, 1, 2))
            frac = area / img_area
            if frac < 0.02 or frac > max_frac:
                continue
            if not cv2.isContourConvex(quad.astype(np.int32)):
                continue
            _, _, aspect, _ = quad_metrics(quad.reshape(-1, 1, 2))
            if not (0.52 <= aspect <= 0.90):
                continue
            # edge support along the perimeter
            hits = total = 0
            for k in range(4):
                p0, p1 = quad[k], quad[(k + 1) % 4]
                for t in np.linspace(0.05, 0.95, perim_samples):
                    x, y = p0 + t * (p1 - p0)
                    xi, yi = int(round(x)), int(round(y))
                    total += 1
                    if 0 <= xi < iw and 0 <= yi < ih and edges_dil[yi, xi]:
                        hits += 1
            support = hits / max(total, 1)
            if support < 0.65:
                continue
            # a real card is full of printed detail (title, art, text);
            # a blank patch of box/table bounded by four accidental lines
            # has an empty interior — reject it
            inner = expand_quad(quad, 0.80).astype(np.int32)
            m = np.zeros((ih, iw), np.uint8)
            cv2.fillPoly(m, [inner], 255)
            inner_area = cv2.countNonZero(m)
            density = cv2.countNonZero(
                cv2.bitwise_and(edges, edges, mask=m)) / max(inner_area, 1)
            if density < 0.02:
                continue
            # fold interior detail into the quality: a blank patch of box
            # or table bounded by four accidental lines scores low even if
            # its outline support is perfect
            quality = support * min(1.0, density / 0.06)
            results.append((quad, quality))

    # deduplicate near-identical quads (many line pairs describe the same
    # rectangle), then keep the best-supported few. Sorting must NOT weight
    # by area: a big box's duplicates would crowd out the card's quad.
    results.sort(key=lambda r: -r[1])
    distinct = []
    for quad, support in results:
        dup = False
        for q2, _ in distinct:
            inter, _ = cv2.intersectConvexConvex(quad, q2)
            a1 = cv2.contourArea(quad.reshape(-1, 1, 2))
            a2 = cv2.contourArea(q2.reshape(-1, 1, 2))
            union = a1 + a2 - inter
            if union > 0 and inter / union > 0.92:
                dup = True
                break
        if not dup:
            distinct.append((quad, support))
        if len(distinct) >= 10:
            break
    return distinct


def aspect_fitness(aspect):
    """1.0 at the true card aspect, falling to 0 as it deviates."""
    return max(0.0, 1.0 - abs(aspect - CARD_ASPECT) / 0.18)


def score_candidate(cnt, img_shape, max_frac=0.90):
    """Score how card-like a contour is. Higher is better; <=0 means reject."""
    ih, iw = img_shape[:2]
    img_area = float(ih * iw)
    # score the convex hull: small nicks from glare bands or background
    # texture fused to the outline shouldn't disqualify a card shape
    hull = cv2.convexHull(cnt)
    area, rect_area, aspect, rectangularity = quad_metrics(hull)
    frac = area / img_area
    if frac < 0.02 or frac > max_frac:
        return 0.0
    # a region spanning nearly the whole frame is the background, not the
    # card (the photo has to contain the entire card, so some margin exists)
    x, y, bw, bh = cv2.boundingRect(cnt)
    if bw > 0.97 * iw and bh > 0.97 * ih:
        return 0.0
    if rectangularity < 0.80:
        return 0.0
    # perspective can stretch the apparent ratio, but not without limit
    if not (0.52 <= aspect <= 0.90):
        return 0.0
    fit = aspect_fitness(aspect)
    if fit <= 0.0:
        return 0.0
    # solidity separates crisp solid card shapes from ragged background
    # blobs whose convex hull merely happens to be card-shaped. Small
    # glare/texture nicks keep solidity high; loose blobs don't. But a
    # ring-like component (card border with a carved-out interior, as the
    # edge-cut masks produce) has hole-driven low solidity while its hull is
    # still a near-perfect rectangle — forgive it in that case.
    solidity = cv2.contourArea(cnt) / max(area, 1.0)
    if solidity < 0.70:
        if rectangularity < 0.95:
            return 0.0
        solidity = rectangularity
    # shape quality dominates; size matters only weakly
    return (rectangularity ** 2) * (solidity ** 2) * fit * (frac ** 0.25)


def find_card_quad(bgr, debug_dir=None, tag="", max_frac=0.90,
                   prefer="score", min_fit=0.0):
    """Find the best card quadrilateral in a BGR image.

    prefer="score" picks the best-scoring candidate; prefer="area" picks the
    largest acceptable one (used by the refinement pass, where both the card
    and the card's inner art box look card-shaped — we want the outer one).

    Returns (quad, aspect_fit) where quad is (4,2) float32 in the input
    image's coordinates, or (None, 0) if nothing card-like was found.
    """
    candidates = []          # dicts: key, hull, fit, rect, solidity, area
    for i, (mask, cleanup_open) in enumerate(candidate_masks(bgr)):
        if cleanup_open:
            # light cleanup so thin bridges to background clutter break off
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                    np.ones((5, 5), np.uint8))
        # RETR_LIST, not RETR_EXTERNAL: a card lying on a dark object over a
        # bright surface is a nested component and must still be found
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            s = score_candidate(cnt, bgr.shape, max_frac=max_frac)
            if s <= 0.0:
                continue
            hull = cv2.convexHull(cnt)
            area, _, aspect, rect = quad_metrics(hull)
            fit = aspect_fitness(aspect)
            if fit < min_fit:
                continue
            sol = cv2.contourArea(cnt) / max(area, 1.0)
            if sol < 0.70 and rect >= 0.95:
                sol = rect          # ring-like component, holes not raggedness
            candidates.append({
                "key": area if prefer == "area" else s,
                "hull": hull, "fit": fit, "rect": rect, "area": area,
                "solidity": sol, "src": "blob",
            })
        if debug_dir:
            cv2.imwrite(os.path.join(debug_dir, f"mask_{tag}_{i}.png"), mask)

    # line-based quads: rescue cases where no threshold isolates the card
    # (glare bridges, touching objects) but its border lines are crisp
    ih, iw = bgr.shape[:2]
    line_quads = find_quads_by_lines(bgr, max_frac=max_frac)
    for quad, support in line_quads:
        hull = cv2.convexHull(quad.reshape(-1, 1, 2))
        area, _, aspect, rect = quad_metrics(hull)
        fit = aspect_fitness(aspect)
        if fit <= 0.0 or fit < min_fit:
            continue
        x, y, bw, bh = cv2.boundingRect(hull.astype(np.int32))
        if bw > 0.97 * iw and bh > 0.97 * ih:
            continue
        frac = area / float(ih * iw)
        s = (support ** 2) * fit * (frac ** 0.25)
        candidates.append({
            "key": area if prefer == "area" else s,
            "hull": hull, "fit": fit, "rect": 1.0, "area": area,
            "solidity": support, "src": "line",
        })

    if not candidates:
        return None, 0.0

    # Containment suppression: a rectangle sitting inside a crisp card-like
    # candidate is interior card detail (art window, text box) — drop it.
    # Only clean solid rectangles may suppress: a ragged background blob or
    # the storage box the card lies on must not suppress the card itself.
    candidates.sort(key=lambda c: c["area"], reverse=True)
    keep = []
    for c in candidates:
        suppressed = False
        for big in keep:
            # only a decisively card-shaped container suppresses its
            # interior; a card-sized storage box (aspect merely in the
            # allowed range) must not swallow the card lying on it. Line
            # quads are geometric hypotheses, not solid evidence — they
            # never suppress.
            if big["src"] != "blob":
                continue
            if not (big["fit"] >= 0.60 and big["rect"] >= 0.90 and
                    big["solidity"] >= 0.85):
                continue
            inter, _ = cv2.intersectConvexConvex(
                big["hull"].reshape(-1, 2).astype(np.float32),
                c["hull"].reshape(-1, 2).astype(np.float32))
            if c["area"] > 0 and inter / c["area"] > 0.90 and \
                    c["area"] < 0.90 * big["area"]:
                suppressed = True
                break
        if not suppressed:
            keep.append(c)

    best = max(keep, key=lambda c: c["key"])
    best_hull, best_fit = best["hull"], best["fit"]
    candidates = [(c["key"], c["hull"], c["fit"]) for c in keep]

    # fuse: different masks often each miss a different (glare-washed) edge;
    # merging hulls that clearly outline the same object recovers the full
    # boundary
    ih, iw = bgr.shape[:2]
    m_best = np.zeros((ih, iw), np.uint8)
    cv2.fillPoly(m_best, [best_hull.astype(np.int32)], 255)
    a_best = cv2.countNonZero(m_best)
    merged_pts = [best_hull.reshape(-1, 2)]
    for _, hull, _ in candidates:
        if hull is best_hull:
            continue
        m = np.zeros((ih, iw), np.uint8)
        cv2.fillPoly(m, [hull.astype(np.int32)], 255)
        inter = cv2.countNonZero(cv2.bitwise_and(m, m_best))
        union = cv2.countNonZero(cv2.bitwise_or(m, m_best))
        if union > 0 and inter / union > 0.80 and \
                cv2.countNonZero(m) < 1.15 * a_best:
            merged_pts.append(hull.reshape(-1, 2))
    fused = cv2.convexHull(np.vstack(merged_pts).astype(np.float32))
    quad = contour_to_quad(fused.astype(np.int32))
    if quad is None:
        return None, 0.0
    _, _, aspect, _ = quad_metrics(fused)
    fit = aspect_fitness(aspect)

    # geometry snap: if a strong line-detected quad outlines (nearly) the
    # same object, prefer its corners — straight border lines are more
    # precise than blob hulls, which bleed into glare and shadows
    q_area = cv2.contourArea(quad.reshape(-1, 1, 2))
    best_snap, best_iou = None, 0.0
    for lq, support in line_quads:
        if support < 0.70:
            continue
        # snapping is a precision tweak of the SAME rectangle: it demands
        # near-identity overlap and may never trade shape quality away
        _, _, lq_aspect, _ = quad_metrics(lq.reshape(-1, 1, 2))
        if aspect_fitness(lq_aspect) < fit - 0.05:
            continue
        inter, _ = cv2.intersectConvexConvex(
            quad.reshape(-1, 2).astype(np.float32),
            lq.reshape(-1, 2).astype(np.float32))
        lq_area = cv2.contourArea(lq.reshape(-1, 1, 2))
        union = q_area + lq_area - inter
        iou = inter / union if union > 0 else 0.0
        if iou > 0.88 and iou > best_iou:
            best_snap, best_iou = lq, iou
    if best_snap is not None:
        _, _, aspect, _ = quad_metrics(best_snap.reshape(-1, 1, 2))
        return best_snap.copy(), aspect_fitness(aspect)

    return quad, fit


# ----------------------------------------------------------------------------
# main entry
# ----------------------------------------------------------------------------

def _detect_scaled(bgr, debug_dir=None, tag="", max_frac=0.90,
                   prefer="score", min_fit=0.0):
    """Run detection on a downscaled copy; return (quad_fullres, aspect_fit)."""
    max_dim = 1000.0
    scale = min(1.0, max_dim / max(bgr.shape[:2]))
    small = cv2.resize(bgr, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    quad, fit = find_card_quad(small, debug_dir=debug_dir, tag=tag,
                               max_frac=max_frac, prefer=prefer,
                               min_fit=min_fit)
    if quad is None:
        return None, 0.0
    return quad / scale, fit


def _portrait_warp_matrix(quad, img_shape):
    """Homography mapping an (expanded, ordered) quad to the output rect."""
    h, w = img_shape[:2]
    quad = expand_quad(quad)
    quad = order_points_portrait(quad)
    quad[:, 0] = np.clip(quad[:, 0], -0.02 * w, 1.02 * w)
    quad[:, 1] = np.clip(quad[:, 1], -0.02 * h, 1.02 * h)
    return cv2.getPerspectiveTransform(quad.astype(np.float32), DST_RECT)


def snap_sides_to_gradient(bgr, quad):
    """Shift each quad side outward (or slightly inward) to the strongest
    local image gradient — the card's physical edge. The detected hull often
    sits a few pixels inside the true border (mask erosion, edge-cut bands);
    this recovers the exact boundary."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gm = cv2.magnitude(gx, gy)
    ih, iw = gray.shape

    q = np.asarray(quad, np.float32).reshape(4, 2)
    c = q.mean(axis=0)
    side_len = np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i])
                        for i in range(4)])
    s_in = max(3, int(0.010 * side_len))
    s_out = max(5, int(0.018 * side_len))

    lines = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        d = p1 - p0
        L = np.linalg.norm(d)
        if L < 1:
            return quad
        d = d / L
        n = np.array([-d[1], d[0]])
        mid = 0.5 * (p0 + p1)
        if np.dot(n, mid - c) < 0:        # make the normal point outward
            n = -n
        samples = []          # (edge point, offset) along the side
        for t in np.linspace(0.10, 0.90, 21):
            base = p0 + t * (p1 - p0)
            best_o, best_g = None, 0.0
            for o in range(-s_in, s_out + 1):
                x, y = base + o * n
                xi, yi = int(round(x)), int(round(y))
                if not (0 <= xi < iw and 0 <= yi < ih):
                    continue
                g = gm[yi, xi]
                if g > best_g:
                    best_g, best_o = g, o
            if best_o is not None and best_g > 30:
                samples.append((base + best_o * n, best_o))
        if len(samples) >= 6:
            # robust line fit through the found edge points: corrects both
            # offset and small angular error of the side
            offs = np.array([o for _, o in samples], np.float32)
            med = np.median(offs)
            keep_pts = [p for (p, o) in samples if abs(o - med) <= 3]
            if len(keep_pts) >= 6:
                vx, vy, x0, y0 = cv2.fitLine(
                    np.array(keep_pts, np.float32),
                    cv2.DIST_L2, 0, 0.01, 0.01).ravel()
                lines.append((np.array([x0, y0]), np.array([vx, vy])))
                continue
            lines.append((p0 + med * n, d))
        else:
            lines.append((p0, d))

    corners = []
    for i in range(4):
        p = _line_intersection(lines[i - 1][0], lines[i - 1][1],
                               lines[i][0], lines[i][1])
        if p is None:
            return quad
        corners.append(p)
    snapped = np.array(corners, np.float32)
    # sanity: stay close to the input quad
    if np.any(np.linalg.norm(snapped - q, axis=1) > 0.04 * side_len + s_out):
        return quad
    return snapped


def detect_card_quad(bgr, debug_dir=None, tag="", max_refine=2):
    """Detect the card and return its 4 corners in full-res image
    coordinates, ordered for a portrait warp. Returns None if not found.

    After the initial detection the crop is re-examined: if it contains a
    clearly more card-shaped quad (we grabbed the box/binder the card lies
    on), or a slightly smaller quad hugging most of the crop (sleeve or
    toploader margin), we zoom in on that instead.
    """
    quad, fit = _detect_scaled(bgr, debug_dir=debug_dir, tag=tag)
    if quad is None:
        return None

    for r in range(max_refine):
        # Refine only when the detected shape is emphatically NOT card-like
        # (e.g. we grabbed the storage box the card lies on). If the outer
        # quad plausibly is the card already — even foreshortened by
        # perspective — zooming in can only cut into the card (its art
        # window and text box are card-like rectangles too).
        if fit >= 0.35:
            break
        # Warp the current quad to a rectangle of its own natural aspect —
        # forcing it into the card aspect would distort everything inside
        # the crop and make the real card unrecognizable by its ratio.
        q = order_points_portrait(expand_quad(quad.copy()))
        wq = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
        hq = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
        if wq < 10 or hq < 10:
            break
        rh = 1024
        rw = int(round(rh * wq / hq))
        rw = max(100, min(rw, 2048))
        dst = np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]],
                       dtype=np.float32)
        M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
        warped = cv2.warpPerspective(bgr, M, (rw, rh))
        # Near-full-frame blobs are just the crop itself — only accept
        # clearly smaller quads with a solidly card-like aspect. Prefer the
        # largest one: both the card and its inner art box qualify, and we
        # want the card.
        inner, inner_fit = _detect_scaled(
            warped, debug_dir=debug_dir, tag=f"{tag}_r{r}",
            max_frac=0.75, prefer="area", min_fit=0.5)
        if inner is None:
            break
        # accept the inner quad only when the outer detection was clearly
        # not the card itself, i.e. the inner shape matches the card aspect
        # much better (card lying on a box/binder). Never zoom in on a
        # same-aspect inner rectangle: that's the card's own frame/art box.
        if not inner_fit > fit + 0.15:
            break
        # map inner corners back to original image coordinates
        Minv = np.linalg.inv(M)
        quad = cv2.perspectiveTransform(
            inner.reshape(-1, 1, 2).astype(np.float32), Minv).reshape(4, 2)
        fit = inner_fit

    h, w = bgr.shape[:2]
    quad = snap_sides_to_gradient(bgr, quad)
    quad = expand_quad(quad, 1.015)
    quad = order_points_portrait(quad)
    quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
    return quad.astype(np.float32)


def extract_card(bgr, debug_dir=None, tag=""):
    """Extract the card from a photo.

    Returns the warped portrait card image (OUT_W x OUT_H), or None if no
    card-like shape was found.
    """
    quad = detect_card_quad(bgr, debug_dir=debug_dir, tag=tag)
    if quad is None:
        return None
    M = cv2.getPerspectiveTransform(quad, DST_RECT)
    return cv2.warpPerspective(bgr, M, (OUT_W, OUT_H),
                               flags=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", help="input photo(s)")
    ap.add_argument("-o", "--out-dir", default=".",
                    help="directory for extracted card images")
    ap.add_argument("--debug", action="store_true",
                    help="also dump intermediate segmentation masks")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    failures = 0
    for path in args.inputs:
        bgr = cv2.imread(path)
        if bgr is None:
            print(f"ERROR: cannot read {path}", file=sys.stderr)
            failures += 1
            continue
        tag = os.path.splitext(os.path.basename(path))[0]
        debug_dir = args.out_dir if args.debug else None
        card = extract_card(bgr, debug_dir=debug_dir, tag=tag)
        if card is None:
            print(f"FAILED: no card found in {path}", file=sys.stderr)
            failures += 1
            continue
        out_path = os.path.join(args.out_dir, f"{tag}_card.png")
        cv2.imwrite(out_path, card)
        print(f"OK: {path} -> {out_path}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

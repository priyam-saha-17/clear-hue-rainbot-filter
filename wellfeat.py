"""Per-well features for spoiled-well detection."""
import numpy as np
import cv2

WELLS = [f"{r}{c}" for r in "ABCD" for c in range(1, 7)]


def well_crop(img, x, y, r):
    h, w = img.shape[:2]
    y0, y1, x0, x1 = max(0, y - r), min(h, y + r + 1), max(0, x - r), min(w, x + r + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d2 = ((xx - x) ** 2 + (yy - y) ** 2) / float(r * r)
    return img[y0:y1, x0:x1], d2


def lab_of(rgb_u8):
    return cv2.cvtColor(rgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def features(img, wells, radius, plastic_gain=None):
    """img uint8 RGB. Returns (names, matrix 24 x F)."""
    work = img
    if plastic_gain is not None:
        work = np.clip(img * plastic_gain, 0, 255).astype(np.uint8)
    rows = []
    for wname in WELLS:
        x, y = wells[wname]
        r = radius[wname] if isinstance(radius, dict) else radius
        crop, d2 = well_crop(work, int(x), int(y), int(r))
        inside = d2 <= 1.0
        inner = d2 <= 0.25
        ring = (d2 > 0.5) & (d2 <= 1.0)
        lab = lab_of(crop)
        P = lab[inside]
        med = np.median(P, axis=0)
        dv = P - med
        dist = np.sqrt((dv ** 2).sum(1))
        L = P[:, 0]
        chroma = np.hypot(P[:, 1], P[:, 2])
        rgbP = crop[inside].astype(np.float32)
        q = np.percentile(dist, [50, 75, 90, 95, 99])
        f = list(med) + [np.hypot(med[1], med[2])]
        f += list(q)
        f += [(dist > t).mean() for t in (5, 10, 20, 35)]
        f += list(np.percentile(dv[:, 0], [1, 5, 25, 75, 95, 99]))
        f += list(np.percentile(dv[:, 1], [5, 95])) + list(np.percentile(dv[:, 2], [5, 95]))
        mi = np.median(lab[inner], axis=0)
        mr = np.median(lab[ring], axis=0)
        f += list(mi - mr) + [np.linalg.norm(mi - mr)]
        f += [(rgbP.min(1) > 240).mean(), (rgbP.min(1) > 200).mean(), (rgbP.max(1) < 110).mean()]
        # grey and yellow pixel fractions (pipette tip, text)
        f += [((chroma < 8) & (L < 50)).mean(), ((P[:, 2] - med[2]) > 25).mean()]
        # local structure: gradient energy
        g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        gm = np.hypot(gx, gy)[d2 <= 0.8]
        f += [gm.mean(), np.percentile(gm, 90), np.percentile(gm, 99)]
        # spread of median over quadrants
        hh, ww = d2.shape
        yy, xx = np.mgrid[0:hh, 0:ww]
        cy, cx = hh / 2, ww / 2
        qs = []
        for m in [(yy < cy) & (xx < cx), (yy < cy) & (xx >= cx), (yy >= cy) & (xx < cx), (yy >= cy) & (xx >= cx)]:
            sel = m & inside
            qs.append(np.median(lab[sel], axis=0))
        qs = np.array(qs)
        f += [np.linalg.norm(qs - med, axis=1).max(), np.linalg.norm(qs - med, axis=1).mean()]
        rows.append(f)
    return np.array(rows, np.float32)

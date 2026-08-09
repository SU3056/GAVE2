"""
Conservative skeleton-graph A/V consistency.

Does NOT rebuild A/V maps from scratch (that broke connectivity and raised errors).
Instead:
1) Skeletonize vessel mask
2) Split into junction-bounded segments
3) Only correct short / low-confidence segments when strong neighbors agree
4) Apply a small local intensity transfer; leave seg and confident regions untouched
"""
import numpy as np
import cv2
from skimage.morphology import skeletonize


def _neighbors(y, x, h, w):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                yield ny, nx


def _degree_map(skel):
    # Fast 8-neighbor count via convolution
    k = np.array([[1, 1, 1],
                  [1, 0, 1],
                  [1, 1, 1]], dtype=np.uint8)
    return cv2.filter2D(skel.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT)


def _trace_segments(skel, deg):
    h, w = skel.shape
    visited = np.zeros_like(skel, dtype=bool)
    nodes = set(zip(*np.where((skel > 0) & ((deg == 1) | (deg >= 3)))))
    segments = []

    def step_from(y0, x0, y1, x1):
        path = [(y0, x0), (y1, x1)]
        py, px = y0, x0
        cy, cx = y1, x1
        visited[cy, cx] = True
        while True:
            if (cy, cx) in nodes and (cy, cx) != (y0, x0):
                break
            nxt = [(ny, nx) for ny, nx in _neighbors(cy, cx, h, w)
                   if skel[ny, nx] and (ny, nx) != (py, px)]
            if not nxt:
                break
            ny, nx = nxt[0]
            if len(nxt) > 1:
                for ty, tx in nxt:
                    if not visited[ty, tx] or (ty, tx) in nodes:
                        ny, nx = ty, tx
                        break
            py, px = cy, cx
            cy, cx = ny, nx
            path.append((cy, cx))
            if (cy, cx) in nodes:
                break
            visited[cy, cx] = True
        return path

    for y0, x0 in list(nodes):
        for ny, nx in _neighbors(y0, x0, h, w):
            if not skel[ny, nx]:
                continue
            if visited[ny, nx] and (ny, nx) not in nodes:
                continue
            if (ny, nx) in nodes:
                if visited[ny, nx] and deg[ny, nx] != 1:
                    continue
                visited[ny, nx] = True
                segments.append([(y0, x0), (ny, nx)])
                continue
            path = step_from(y0, x0, ny, nx)
            if len(path) >= 2:
                segments.append(path)

    ys, xs = np.where(skel & ~visited)
    for y, x in zip(ys, xs):
        if visited[y, x] or not skel[y, x]:
            continue
        path = [(y, x)]
        visited[y, x] = True
        cy, cx = y, x
        while True:
            moved = False
            for ny, nx in _neighbors(cy, cx, h, w):
                if skel[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    path.append((ny, nx))
                    cy, cx = ny, nx
                    moved = True
                    break
            if not moved:
                break
        if len(path) >= 2:
            segments.append(path)
    return segments


def _segment_score(path, art, vei):
    ys = np.fromiter((p[0] for p in path), dtype=np.int32, count=len(path))
    xs = np.fromiter((p[1] for p in path), dtype=np.int32, count=len(path))
    a = float(art[ys, xs].mean()) if len(path) else 0.0
    v = float(vei[ys, xs].mean()) if len(path) else 0.0
    return a, v, a - v


def _dilate_path_mask(shape, path, radius=2):
    m = np.zeros(shape, dtype=np.uint8)
    for y, x in path:
        m[y, x] = 1
    if radius > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        m = cv2.dilate(m, k)
    return m.astype(bool)


def refine_av_by_skeleton(seg_u8, art_u8, vei_u8,
                          vessel_thr=127, soft_thr=40,
                          conf_margin=25.0, short_len=20,
                          neighbor_margin=30.0,
                          dilate_radius=2,
                          intensity_floor=0):
    """
    Conservative A/V cleanup. Returns (art, vei, final_bgr).
    final_bgr = [Vein, Vessel, Artery].
    seg is never modified.
    """
    seg = np.asarray(seg_u8)
    art0 = np.asarray(art_u8)
    vei0 = np.asarray(vei_u8)
    if seg.ndim == 3:
        seg = seg[:, :, 0]
    if art0.ndim == 3:
        art0 = art0[:, :, 0]
    if vei0.ndim == 3:
        vei0 = vei0[:, :, 0]

    seg_out = seg.astype(np.uint8).copy()
    art_out = art0.astype(np.uint8).copy()
    vei_out = vei0.astype(np.uint8).copy()
    art = art_out.astype(np.float32)
    vei = vei_out.astype(np.float32)

    vessel = ((seg_out >= soft_thr) | (art_out >= soft_thr) | (vei_out >= soft_thr)).astype(np.uint8)
    if vessel.max() == 0:
        final = np.stack([vei_out, seg_out, art_out], axis=-1)
        return art_out, vei_out, final

    skel = skeletonize(vessel.astype(bool))
    if skel.sum() < 5:
        final = np.stack([vei_out, seg_out, art_out], axis=-1)
        return art_out, vei_out, final

    deg = _degree_map(skel)
    segments = _trace_segments(skel, deg)
    if not segments:
        final = np.stack([vei_out, seg_out, art_out], axis=-1)
        return art_out, vei_out, final

    labels = []
    scores = []
    for path in segments:
        a, v, diff = _segment_score(path, art, vei)
        labels.append(1 if diff >= 0 else 2)
        scores.append((a, v, diff, len(path)))

    node_to_segs = {}
    for i, path in enumerate(segments):
        for p in (path[0], path[-1]):
            node_to_segs.setdefault(p, []).append(i)

    # Only touch short OR weakly voted segments that disagree with strong neighbors
    fix_mask_art = np.zeros(skel.shape, dtype=bool)  # force toward artery
    fix_mask_vei = np.zeros(skel.shape, dtype=bool)

    for i, path in enumerate(segments):
        a, v, diff, length = scores[i]
        weak = abs(diff) < conf_margin or length <= short_len
        if not weak:
            continue

        votes = []
        for p in (path[0], path[-1]):
            for j in node_to_segs.get(p, []):
                if j == i:
                    continue
                na, nv, nd, nl = scores[j]
                if abs(nd) < neighbor_margin or nl < short_len:
                    continue
                votes.append((1 if nd >= 0 else 2, nl * abs(nd)))
        if len(votes) < 1:
            continue
        wa = sum(w for lab, w in votes if lab == 1)
        wv = sum(w for lab, w in votes if lab == 2)
        if wa == wv:
            continue
        target = 1 if wa > wv else 2
        # only flip if current segment label disagrees with neighbor consensus
        if labels[i] == target and abs(diff) >= conf_margin * 0.5:
            continue
        # require clear neighbor agreement (not a crossing with mixed neighbors)
        if min(wa, wv) > 0 and min(wa, wv) / max(wa, wv) > 0.35:
            continue  # mixed neighbors -> likely crossing, leave alone

        band = _dilate_path_mask(skel.shape, path, radius=dilate_radius) & (vessel > 0)
        if target == 1:
            fix_mask_art |= band
        else:
            fix_mask_vei |= band

    # Local boost only — never suppress the other channel (that punched holes
    # and fragmented otherwise 1-CC artery/vein trees).
    if fix_mask_art.any():
        src = np.maximum(art_out[fix_mask_art].astype(np.int16),
                         (seg_out[fix_mask_art].astype(np.int16) * 3) // 4)
        art_out[fix_mask_art] = np.clip(src, 0, 255).astype(np.uint8)

    if fix_mask_vei.any():
        src = np.maximum(vei_out[fix_mask_vei].astype(np.int16),
                         (seg_out[fix_mask_vei].astype(np.int16) * 3) // 4)
        vei_out[fix_mask_vei] = np.clip(src, 0, 255).astype(np.uint8)

    if intensity_floor > 0:
        m = (art_out >= soft_thr)
        art_out[m] = np.maximum(art_out[m], intensity_floor)
        m = (vei_out >= soft_thr)
        vei_out[m] = np.maximum(vei_out[m], intensity_floor)

    final = np.stack([vei_out, seg_out, art_out], axis=-1)
    return art_out, vei_out, final


def refine_folder(input_dir, output_dir=None, **kwargs):
    """Apply conservative graph refinement to an existing prediction folder."""
    import os
    from glob import glob
    from tqdm import tqdm

    if output_dir is None:
        output_dir = input_dir.rstrip('/') + '_avgraph'
    for sub in ('out_seg', 'out_art', 'out_vei', 'out_final'):
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)

    seg_paths = sorted(glob(os.path.join(input_dir, 'out_seg', '*.png')))
    for sp in tqdm(seg_paths, desc='AV-graph refine'):
        name = os.path.basename(sp)
        seg = cv2.imread(sp, cv2.IMREAD_GRAYSCALE)
        art = cv2.imread(os.path.join(input_dir, 'out_art', name), cv2.IMREAD_GRAYSCALE)
        vei = cv2.imread(os.path.join(input_dir, 'out_vei', name), cv2.IMREAD_GRAYSCALE)
        if art is None or vei is None or seg is None:
            continue
        art_o, vei_o, final = refine_av_by_skeleton(seg, art, vei, **kwargs)
        cv2.imwrite(os.path.join(output_dir, 'out_seg', name), final[:, :, 1])
        cv2.imwrite(os.path.join(output_dir, 'out_art', name), art_o)
        cv2.imwrite(os.path.join(output_dir, 'out_vei', name), vei_o)
        cv2.imwrite(os.path.join(output_dir, 'out_final', name), final)
    return output_dir

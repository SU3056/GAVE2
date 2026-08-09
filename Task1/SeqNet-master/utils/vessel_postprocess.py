"""Topology-oriented vessel post-processing (thin vessels + path metrics).

Conservative connectivity:
1) Small-gap ridge-only bridges (no long invented links; no A/V hard-glue)
2) Near orphans kept without forced line merge when ridge is missing
3) Prune short opposite-A/V skeleton bridges (parallel vessels glued together)
"""
import numpy as np
import cv2

try:
    from skimage.morphology import skeletonize
except ImportError:  # pragma: no cover
    skeletonize = None


def hysteresis_threshold(prob_u8, high=85, low=20):
    """Keep pixels >= high, and grow into pixels >= low (8-connected)."""
    img = np.clip(prob_u8, 0, 255).astype(np.uint8)
    strong = (img >= high).astype(np.uint8)
    weak = (img >= low).astype(np.uint8)
    if strong.max() == 0:
        return weak

    kernel = np.ones((3, 3), np.uint8)
    grown = strong.copy()
    prev = -1
    for _ in range(96):
        s = int(grown.sum())
        if s == prev:
            break
        prev = s
        dil = cv2.dilate(grown, kernel, iterations=1)
        grown = np.where((dil > 0) & (weak > 0), 1, 0).astype(np.uint8)
    return grown


def bridge_components(binary, soft_u8, max_gap=10, min_mean_prob=40,
                      min_path_prob=25, thickness=1, art_u8=None, vei_u8=None,
                      av_conflict_margin=25):
    """
    Connect nearby broken tips along a soft vessel ridge.

    Conservative: small gap, thin stroke, require mean+min soft on path,
    refuse bridges that would fuse confident artery with confident vein.
    """
    binary = (binary > 0).astype(np.uint8).copy()
    soft = soft_u8.astype(np.float32)
    h, w = binary.shape
    art = None if art_u8 is None else art_u8.astype(np.float32)
    vei = None if vei_u8 is None else vei_u8.astype(np.float32)

    for _ in range(64):
        num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num <= 2:
            break

        areas = stats[1:, cv2.CC_STAT_AREA]
        main_id = 1 + int(np.argmax(areas))
        main = (labels == main_id).astype(np.uint8)
        dist = cv2.distanceTransform((1 - main).astype(np.uint8), cv2.DIST_L2, 3)

        best = None
        for cid in range(1, num):
            if cid == main_id:
                continue
            ys, xs = np.where(labels == cid)
            if len(ys) == 0:
                continue
            dvals = dist[ys, xs]
            k = int(np.argmin(dvals))
            gap = float(dvals[k])
            if gap < 1.0 or gap > max_gap:
                continue
            y0, x0 = int(ys[k]), int(xs[k])
            r = int(np.ceil(gap)) + 2
            y1, y2 = max(0, y0 - r), min(h, y0 + r + 1)
            x1, x2 = max(0, x0 - r), min(w, x0 + r + 1)
            local_main = np.argwhere(main[y1:y2, x1:x2] > 0)
            if len(local_main) == 0:
                continue
            local_main = local_main + np.array([y1, x1])
            d2 = (local_main[:, 0] - y0) ** 2 + (local_main[:, 1] - x0) ** 2
            ym, xm = map(int, local_main[int(np.argmin(d2))])

            n_samples = max(int(gap) * 3, 7)
            yy = np.clip(np.linspace(y0, ym, n_samples).astype(np.int32), 0, h - 1)
            xx = np.clip(np.linspace(x0, xm, n_samples).astype(np.int32), 0, w - 1)
            path_soft = soft[yy, xx]
            mean_p = float(path_soft.mean())
            min_p = float(path_soft.min())
            mid = path_soft[len(path_soft) // 3: 2 * len(path_soft) // 3]
            mid_p = float(mid.mean()) if len(mid) else mean_p
            if mean_p < min_mean_prob or min_p < min_path_prob or mid_p < min_path_prob:
                continue

            if art is not None and vei is not None:
                a0 = float(art[ys, xs].mean())
                v0 = float(vei[ys, xs].mean())
                am = float(art[main > 0].mean()) if main.any() else 0.0
                vm = float(vei[main > 0].mean()) if main.any() else 0.0
                a_end, v_end = float(art[y0, x0]), float(vei[y0, x0])
                a_m, v_m = float(art[ym, xm]), float(vei[ym, xm])

                def _lab(a, v):
                    if (a - v) >= av_conflict_margin:
                        return 1
                    if (v - a) >= av_conflict_margin:
                        return 2
                    return 0

                lab0, labm = _lab(a0, v0), _lab(am, vm)
                lab_e, lab_t = _lab(a_end, v_end), _lab(a_m, v_m)
                if lab0 and labm and lab0 != labm:
                    continue
                if lab_e and lab_t and lab_e != lab_t:
                    continue

            if best is None or gap < best[0]:
                best = (gap, y0, x0, ym, xm)

        if best is None:
            break

        _, y0, x0, ym, xm = best
        cv2.line(binary, (x0, y0), (xm, ym), 1, thickness)

    return binary


def remove_small_components(binary, min_size=6):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    out = np.zeros_like(binary, dtype=np.uint8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            out[labels == i] = 1
    return out


def keep_main_and_near(binary, soft_u8, max_orphan_gap=10, min_mean_prob=35,
                       min_path_prob=22, thickness=1, attach=True):
    """
    Keep orphan components near the main tree. Only draw a bridge when a soft
    ridge exists; otherwise keep the orphan detached (no false fusion).
    """
    binary = (binary > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num <= 2:
        return binary

    areas = stats[1:, cv2.CC_STAT_AREA]
    main_id = 1 + int(np.argmax(areas))
    main = (labels == main_id).astype(np.uint8)
    dist = cv2.distanceTransform((1 - main).astype(np.uint8), cv2.DIST_L2, 3)

    keep = main.copy()
    soft = soft_u8.astype(np.float32)
    h, w = binary.shape
    for cid in range(1, num):
        if cid == main_id:
            continue
        ys, xs = np.where(labels == cid)
        gap = float(dist[ys, xs].min())
        if gap > max_orphan_gap:
            continue
        if soft[ys, xs].mean() < min_mean_prob:
            continue

        k = int(np.argmin(dist[ys, xs]))
        y0, x0 = int(ys[k]), int(xs[k])
        r = int(np.ceil(gap)) + 2
        y1, y2 = max(0, y0 - r), min(h, y0 + r + 1)
        x1, x2 = max(0, x0 - r), min(w, x0 + r + 1)
        local_main = np.argwhere(main[y1:y2, x1:x2] > 0)
        if len(local_main) == 0:
            keep[labels == cid] = 1
            continue
        local_main = local_main + np.array([y1, x1])
        d2 = (local_main[:, 0] - y0) ** 2 + (local_main[:, 1] - x0) ** 2
        ym, xm = map(int, local_main[int(np.argmin(d2))])

        bridged = False
        if attach and gap >= 1.0:
            n_samples = max(int(gap) * 3, 7)
            yy = np.clip(np.linspace(y0, ym, n_samples).astype(np.int32), 0, h - 1)
            xx = np.clip(np.linspace(x0, xm, n_samples).astype(np.int32), 0, w - 1)
            path_soft = soft[yy, xx]
            if (float(path_soft.mean()) >= min_mean_prob and
                    float(path_soft.min()) >= min_path_prob):
                cv2.line(keep, (x0, y0), (xm, ym), 1, thickness)
                bridged = True

        keep[labels == cid] = 1
        if bridged:
            main = keep.copy()
            dist = cv2.distanceTransform((1 - main).astype(np.uint8), cv2.DIST_L2, 3)

    return keep


def enhance_connectivity(prob_uint8, high=85, low=20, close_ksize=3,
                         max_gap=10, min_mean_prob=40, min_size=6, thickness=1,
                         intensity_floor=180, min_path_prob=25):
    """
    Keep thin vessels with conservative reconnection:
    1) soft low-threshold mask (capillaries)
    2) hysteresis + light closing + ridge-only bridges
    3) keep near orphans; bridge only when soft ridge exists
    4) lift kept pixels to >= intensity_floor for binary path metrics
    """
    img = np.clip(prob_uint8, 0, 255).astype(np.uint8)

    soft_mask = remove_small_components((img >= low).astype(np.uint8), min_size=min_size)

    topo = hysteresis_threshold(img, high=high, low=low)
    if close_ksize and close_ksize > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        topo = cv2.morphologyEx(topo, cv2.MORPH_CLOSE, kernel)
    topo = bridge_components(
        topo, img, max_gap=max_gap, min_mean_prob=min_mean_prob,
        min_path_prob=min_path_prob, thickness=thickness,
    )

    keep = ((soft_mask > 0) | (topo > 0)).astype(np.uint8)
    keep = bridge_components(
        keep, img,
        max_gap=max(4, max_gap // 2),
        min_mean_prob=max(min_mean_prob, 45),
        min_path_prob=max(min_path_prob, 30),
        thickness=1,
    )
    keep = keep_main_and_near(
        keep, img,
        max_orphan_gap=max_gap,
        min_mean_prob=max(25, min_mean_prob - 10),
        min_path_prob=max(18, min_path_prob - 5),
        thickness=1,
        attach=True,
    )

    out = np.zeros_like(img, dtype=np.uint8)
    out[keep > 0] = np.maximum(img[keep > 0], np.uint8(intensity_floor))
    return out


# ---------------------------------------------------------------------------
# False-bridge prune (needs joint A/V maps)
# ---------------------------------------------------------------------------

def _neighbors8(y, x, h, w):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                yield ny, nx


def _degree_map(skel):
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
            nxt = [(ny, nx) for ny, nx in _neighbors8(cy, cx, h, w)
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
        for ny, nx in _neighbors8(y0, x0, h, w):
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
            for ny, nx in _neighbors8(cy, cx, h, w):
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


def prune_spurious_bridges(seg_u8, art_u8, vei_u8, vessel_mask=None,
                           soft_u8=None, max_bridge_len=14,
                           weak_mid=30, dilate_radius=1):
    """
    Cut short skeleton links that fuse opposite A/V (parallel vessels glued),
    or weak mid-path invented bridges. Returns (seg, art, vei).
    """
    seg = np.asarray(seg_u8)
    art = np.asarray(art_u8)
    vei = np.asarray(vei_u8)
    if seg.ndim == 3:
        seg = seg[:, :, 0]
    if art.ndim == 3:
        art = art[:, :, 0]
    if vei.ndim == 3:
        vei = vei[:, :, 0]
    seg = seg.astype(np.uint8).copy()
    art = art.astype(np.uint8).copy()
    vei = vei.astype(np.uint8).copy()

    if vessel_mask is None:
        vessel = ((seg >= 40) | (art >= 40) | (vei >= 40)).astype(np.uint8)
    else:
        vessel = (vessel_mask > 0).astype(np.uint8).copy()

    if vessel.max() == 0 or skeletonize is None:
        return seg, art, vei

    soft = (soft_u8 if soft_u8 is not None else
            np.maximum(np.maximum(seg, art), vei)).astype(np.float32)

    skel = skeletonize(vessel.astype(bool))
    if int(skel.sum()) < 5:
        return seg, art, vei

    deg = _degree_map(skel)
    segments = _trace_segments(skel, deg)
    if not segments:
        return seg, art, vei

    def end_label(y, x, rad=2):
        y1, y2 = max(0, y - rad), min(skel.shape[0], y + rad + 1)
        x1, x2 = max(0, x - rad), min(skel.shape[1], x + rad + 1)
        patch_a = float(art[y1:y2, x1:x2].mean())
        patch_v = float(vei[y1:y2, x1:x2].mean())
        if abs(patch_a - patch_v) < 15:
            return 0
        return 1 if patch_a > patch_v else 2

    cut = np.zeros_like(skel, dtype=bool)
    for path in segments:
        length = len(path)
        if length < 2:
            continue
        if length > max(max_bridge_len, 40):
            continue
        y0, x0 = path[0]
        y1, x1 = path[-1]
        l0, l1 = end_label(y0, x0), end_label(y1, x1)
        ys = np.fromiter((p[0] for p in path), dtype=np.int32, count=length)
        xs = np.fromiter((p[1] for p in path), dtype=np.int32, count=length)
        mid = soft[ys, xs]
        mid_p = float(mid[len(mid) // 3: 2 * len(mid) // 3].mean()) if length >= 3 else float(mid.mean())
        opposite = l0 and l1 and l0 != l1
        end_soft = 0.5 * (float(soft[y0, x0]) + float(soft[y1, x1]))
        weak_bridge = (length <= max_bridge_len and mid_p < weak_mid and
                       end_soft >= mid_p + 25)
        # Opposite-end segment = fusion path (true crossing is a shared junction node)
        if opposite and length >= 3:
            pass
        elif weak_bridge:
            pass
        else:
            continue
        for y, x in path[1:-1]:
            cut[y, x] = True
        if opposite and length >= 5:
            for y, x in path:
                cut[y, x] = True

    if not cut.any():
        return seg, art, vei

    band = cut.astype(np.uint8)
    if dilate_radius > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate_radius + 1, 2 * dilate_radius + 1))
        band = cv2.dilate(band, k)
    radius = cv2.distanceTransform(vessel, cv2.DIST_L2, 3)
    erase = (band > 0) & (radius <= 2.0)
    if erase.any():
        seg[erase] = 0
        art[erase] = 0
        vei[erase] = 0
    return seg, art, vei


def _dilate_path(shape, path, radius=1):
    m = np.zeros(shape, dtype=np.uint8)
    for y, x in path:
        m[y, x] = 1
    if radius > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        m = cv2.dilate(m, k)
    return m.astype(bool)


def assign_unclassified_av(seg_u8, art_u8, vei_u8,
                           vessel_thr=40, conf_thr=100,
                           conf_margin=25.0, min_conf_len=10,
                           dilate_radius=1, intensity_floor=160,
                           max_iters=6, thick_radius=2.2,
                           thin_max_dist=28.0):
    """
    Assign A/V only where seg has vessel but art/vei are both missing.

    - Thick trunks: skeleton-neighbor propagation only when neighbors agree;
      never Euclidean nearest-class fill (that caused major trunk swaps).
    - Thin vessels: neighbor propagation, then limited-distance nearest seed.
    - Never overwrite pixels that already show a soft A/V preference.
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

    vessel = (seg_out >= vessel_thr).astype(np.uint8)
    if vessel.max() == 0:
        return seg_out, art_out, vei_out

    art_f = art_out.astype(np.float32)
    vei_f = vei_out.astype(np.float32)
    # Strict: only truly missing A/V — do NOT touch soft near-ties on trunks
    unclassified = (vessel > 0) & (art_f < vessel_thr) & (vei_f < vessel_thr)
    if not unclassified.any():
        return seg_out, art_out, vei_out

    radius = cv2.distanceTransform(vessel, cv2.DIST_L2, 3)
    thick_unc = unclassified & (radius >= thick_radius)
    thin_unc = unclassified & (radius < thick_radius)

    if skeletonize is not None and int(vessel.sum()) >= 5:
        skel = skeletonize(vessel.astype(bool))
        deg = _degree_map(skel)
        segments = _trace_segments(skel, deg)

        n = len(segments)
        labels = np.zeros(n, dtype=np.int8)  # 0 unknown, 1 art, 2 vei
        conf = np.zeros(n, dtype=bool)
        scores = []
        for i, path in enumerate(segments):
            ys = np.fromiter((p[0] for p in path), dtype=np.int32, count=len(path))
            xs = np.fromiter((p[1] for p in path), dtype=np.int32, count=len(path))
            a = float(art_f[ys, xs].mean())
            v = float(vei_f[ys, xs].mean())
            diff = a - v
            # local caliber along segment
            rad_m = float(radius[ys, xs].mean()) if len(path) else 0.0
            scores.append((a, v, diff, len(path), rad_m))
            # Seed only from already-classified evidence (not missing)
            if abs(diff) >= conf_margin and max(a, v) >= conf_thr and len(path) >= min_conf_len:
                labels[i] = 1 if diff >= 0 else 2
                conf[i] = True
            elif abs(diff) >= conf_margin and max(a, v) >= vessel_thr * 2:
                labels[i] = 1 if diff >= 0 else 2

        node_to_segs = {}
        for i, path in enumerate(segments):
            for p in (path[0], path[-1]):
                node_to_segs.setdefault(p, []).append(i)
        adj = [[] for _ in range(n)]
        for segs in node_to_segs.values():
            for i in segs:
                for j in segs:
                    if i != j:
                        adj[i].append(j)

        def _mixed(votes):
            if votes[1] == 0 or votes[2] == 0:
                return False
            return min(votes[1], votes[2]) / max(votes[1], votes[2]) > 0.35

        # Propagate only onto segments that are mostly unclassified
        for _ in range(max_iters):
            changed = False
            for i in range(n):
                if conf[i] and labels[i] != 0:
                    continue
                a, v, diff, length, rad_m = scores[i]
                # already has soft preference — leave alone
                if max(a, v) >= vessel_thr and abs(diff) >= conf_margin * 0.5:
                    continue
                votes = {1: 0.0, 2: 0.0}
                for j in adj[i]:
                    if labels[j] == 0:
                        continue
                    ja, jv, jdiff, jlen, _ = scores[j]
                    w = float(jlen) * (abs(jdiff) + 1.0)
                    if conf[j]:
                        w *= 3.0
                    votes[int(labels[j])] += w
                if votes[1] == 0 and votes[2] == 0:
                    continue
                if _mixed(votes):
                    continue
                # Thick stubs need a clear one-sided vote
                if rad_m >= thick_radius:
                    if min(votes[1], votes[2]) > 0:
                        continue
                    if max(votes[1], votes[2]) < 50:
                        continue
                target = 1 if votes[1] >= votes[2] else 2
                if labels[i] != target:
                    labels[i] = target
                    changed = True
                conf[i] = True
            if not changed:
                break

        for i, path in enumerate(segments):
            lab = int(labels[i])
            if lab == 0:
                continue
            # Only paint truly unclassified pixels in this band
            band = _dilate_path(skel.shape, path, radius=dilate_radius) & unclassified
            if not band.any():
                continue
            a, v, diff, length, rad_m = scores[i]
            # Extra guard: thick band only if this segment was confidently labeled
            if rad_m >= thick_radius and not conf[i]:
                continue
            base = np.maximum(seg_out[band].astype(np.int16), intensity_floor)
            if lab == 1:
                art_out[band] = np.clip(
                    np.maximum(art_out[band].astype(np.int16), base), 0, 255
                ).astype(np.uint8)
            else:
                vei_out[band] = np.clip(
                    np.maximum(vei_out[band].astype(np.int16), base), 0, 255
                ).astype(np.uint8)

        art_f = art_out.astype(np.float32)
        vei_f = vei_out.astype(np.float32)
        unclassified = (vessel > 0) & (art_f < vessel_thr) & (vei_f < vessel_thr)
        thin_unc = unclassified & (radius < thick_radius)

    # Fallback ONLY for thin unclassified vessels, with distance cap
    if thin_unc.any():
        art_seed = (art_out >= conf_thr) & (art_out.astype(np.int16) > vei_out.astype(np.int16) + int(conf_margin * 0.5))
        vei_seed = (vei_out >= conf_thr) & (vei_out.astype(np.int16) > art_out.astype(np.int16) + int(conf_margin * 0.5))
        if art_seed.any() or vei_seed.any():
            if art_seed.any() and vei_seed.any():
                da = cv2.distanceTransform((~art_seed).astype(np.uint8), cv2.DIST_L2, 3)
                dv = cv2.distanceTransform((~vei_seed).astype(np.uint8), cv2.DIST_L2, 3)
                near = thin_unc & (np.minimum(da, dv) <= thin_max_dist)
                # require clear nearer class (avoid mid-plane ties between trunks)
                to_art = near & (da + 2.0 < dv)
                to_vei = near & (dv + 2.0 < da)
            elif art_seed.any():
                da = cv2.distanceTransform((~art_seed).astype(np.uint8), cv2.DIST_L2, 3)
                to_art = thin_unc & (da <= thin_max_dist)
                to_vei = np.zeros_like(thin_unc)
            else:
                dv = cv2.distanceTransform((~vei_seed).astype(np.uint8), cv2.DIST_L2, 3)
                to_vei = thin_unc & (dv <= thin_max_dist)
                to_art = np.zeros_like(thin_unc)
            base = np.maximum(seg_out, np.uint8(intensity_floor))
            if to_art.any():
                art_out[to_art] = np.maximum(art_out[to_art], base[to_art])
            if to_vei.any():
                vei_out[to_vei] = np.maximum(vei_out[to_vei], base[to_vei])

    return seg_out, art_out, vei_out

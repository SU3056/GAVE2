from __future__ import print_function

import argparse
import logging
import math
import os
import sys
import traceback
from pathlib import Path
from time import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

HERE = Path(__file__).resolve().parent
ORIGINAL_ROOT = HERE.parent / "MNet_DeepCDR-master"
WORKSPACE_ROOT = HERE.parents[2]
sys.path.insert(0, str(ORIGINAL_ROOT))

import cv2
import numpy as np
from PIL import Image
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize, medial_axis
from skimage.transform import rotate, resize
import tensorflow as tf
from tensorflow.python.keras.preprocessing import image
from tqdm import tqdm

from mnet_deep_cdr import Model_DiscSeg as DiscModel, Model_MNet as MNetModel
from mnet_deep_cdr.mnet_utils import pro_process, BW_img, disc_crop

logging.getLogger("PIL").setLevel(logging.WARNING)
logging.getLogger("PIL.PngImagePlugin").setLevel(logging.WARNING)
logging.getLogger("tensorflow").setLevel(logging.WARNING)


DiscROI_size = 600
DiscSeg_size = 640
CDRSeg_size = 400


def parse_args():
    parser = argparse.ArgumentParser(description="Generate GAVE2 Task3 biomarkers from Task2 predictions.")
    default_team = HERE / "submission"
    parser.add_argument("--image-dir", type=str, default=str(WORKSPACE_ROOT / "GAVE2_preliminary" / "validation" / "images"))
    parser.add_argument("--task2-dir", type=str, default=str(default_team / "Task2"))
    parser.add_argument("--team-dir", type=str, default=str(default_team))
    parser.add_argument("--disc-model", type=str, default=str(ORIGINAL_ROOT / "mnet_deep_cdr" / "deep_model" / "Model_DiscSeg_ORIGA.h5"))
    parser.add_argument("--mnet-model", type=str, default=str(ORIGINAL_ROOT / "mnet_deep_cdr" / "deep_model" / "Model_MNet_REFUGE.h5"))
    parser.add_argument("--od-mask-dir", type=str, default=str(default_team / "_od_masks"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--reuse-od", action="store_true")
    parser.add_argument("--gpu-id", type=str, default="0")
    return parser.parse_args()


def configure_tf(gpu_id):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    sess = tf.Session(config=config)
    tf.keras.backend.set_session(sess)


def supported_images(path):
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted([p for p in Path(path).iterdir() if p.suffix.lower() in suffixes])


def segment_one_od(org_img, disc_seg_model, cdr_seg_model):
    temp_img = resize(org_img, (DiscSeg_size, DiscSeg_size, 3)) * 255
    temp_img = np.reshape(temp_img, (1,) + temp_img.shape)
    disc_map = disc_seg_model.predict([temp_img])
    disc_map = BW_img(np.reshape(disc_map, (DiscSeg_size, DiscSeg_size)), 0.5)

    regions = regionprops(label(disc_map))
    if not regions:
        raise RuntimeError("Disc detection failed: no connected component found.")

    largest = max(regions, key=lambda r: r.area)
    c_x = int(largest.centroid[0] * org_img.shape[0] / DiscSeg_size)
    c_y = int(largest.centroid[1] * org_img.shape[1] / DiscSeg_size)
    disc_region, err_xy, crop_xy = disc_crop(org_img, DiscROI_size, c_x, c_y)

    disc_flat = rotate(
        cv2.linearPolar(
            disc_region,
            (DiscROI_size / 2, DiscROI_size / 2),
            DiscROI_size / 2,
            cv2.WARP_FILL_OUTLIERS,
        ),
        -90,
    )

    temp_img = pro_process(disc_flat, CDRSeg_size)
    temp_img = np.reshape(temp_img, (1,) + temp_img.shape)
    _, _, _, _, prob_10 = cdr_seg_model.predict(temp_img)

    prob_map = np.reshape(prob_10, (prob_10.shape[1], prob_10.shape[2], prob_10.shape[3]))
    disc_prob = np.array(Image.fromarray(prob_map[:, :, 0]).resize((DiscROI_size, DiscROI_size)))
    disc_prob[-round(DiscROI_size / 3):, :] = 0
    de_disc_map = cv2.linearPolar(
        rotate(disc_prob, 90),
        (DiscROI_size / 2, DiscROI_size / 2),
        DiscROI_size / 2,
        cv2.WARP_FILL_OUTLIERS + cv2.WARP_INVERSE_MAP,
    )

    de_disc_map = np.array(BW_img(de_disc_map, 0.5), dtype=np.uint8) * 255
    full_mask = np.zeros((org_img.shape[0], org_img.shape[1]), dtype=np.uint8)
    full_mask[crop_xy[0]:crop_xy[1], crop_xy[2]:crop_xy[3]] = de_disc_map[
        err_xy[0]:err_xy[1], err_xy[2]:err_xy[3]
    ]
    return full_mask


def generate_od_masks(image_dir, output_dir, disc_model_path, mnet_model_path, reuse=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    disc_seg_model = DiscModel.DeepModel(size_set=DiscSeg_size)
    disc_seg_model.load_weights(str(disc_model_path))

    cdr_seg_model = MNetModel.DeepModel(size_set=CDRSeg_size)
    cdr_seg_model.load_weights(str(mnet_model_path))

    for img_path in tqdm(supported_images(image_dir), desc="Segmenting optic disc"):
        out_path = output_dir / (img_path.stem + ".png")
        if reuse and out_path.exists():
            continue
        try:
            org_img = np.asarray(image.load_img(str(img_path)))
            start = time()
            od_mask = segment_one_od(org_img, disc_seg_model, cdr_seg_model)
            Image.fromarray(od_mask).save(str(out_path))
            print("OD mask saved:", out_path, "time:", time() - start)
        except Exception as exc:
            print("Warning: OD segmentation failed for {}: {}".format(img_path.name, exc))
            print(traceback.format_exc())


def get_od_max_circle(od_mask):
    contours, _ = cv2.findContours(od_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return (0, 0), 0.0
    max_contour = max(contours, key=cv2.contourArea)
    (cx, cy), radius = cv2.minEnclosingCircle(max_contour)
    return (int(cx), int(cy)), 2 * radius


def generate_annular_masks(av_img, od_center, dd):
    h, w = av_img.shape[:2]
    cx, cy = od_center
    a_mask = np.zeros((h, w), dtype=np.uint8)
    b_mask = np.zeros((h, w), dtype=np.uint8)
    c_mask = np.zeros((h, w), dtype=np.uint8)
    od_radius = dd / 2
    a_outer_radius = od_radius + 0.5 * dd
    b_outer_radius = od_radius + 1.0 * dd
    c_outer_radius = od_radius + 2.0 * dd
    cv2.circle(a_mask, (cx, cy), int(a_outer_radius), 255, -1)
    cv2.circle(a_mask, (cx, cy), int(od_radius), 0, -1)
    cv2.circle(b_mask, (cx, cy), int(b_outer_radius), 255, -1)
    cv2.circle(b_mask, (cx, cy), int(a_outer_radius), 0, -1)
    cv2.circle(c_mask, (cx, cy), int(c_outer_radius), 255, -1)
    cv2.circle(c_mask, (cx, cy), int(b_outer_radius), 0, -1)
    return a_mask, b_mask, c_mask


def get_top_n_vessels_in_c(vessel_mask, c_mask, top_n=6):
    vessel_in_c = cv2.bitwise_and(vessel_mask, vessel_mask, mask=c_mask)
    _, bin_mask = cv2.threshold(vessel_in_c, 127, 255, cv2.THRESH_BINARY)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bin_mask, 8, cv2.CV_32S)
    vessels = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        vessels.append((-area, x, y, w, h))
    vessels_sorted = sorted(vessels)[:top_n]
    diameters = []
    for area_neg, x, y, w, h in vessels_sorted:
        mask_roi = np.zeros_like(vessel_mask)
        mask_roi[y:y + h, x:x + w] = 255
        vessel_roi = cv2.bitwise_and(vessel_mask, mask_roi)
        skeleton, dist = medial_axis(vessel_roi, return_distance=True)
        vessel_diameters = dist[skeleton] * 2
        diameters.append(vessel_diameters.max())
    if len(diameters) < top_n:
        diameters += [0.0] * (top_n - len(diameters))
    return diameters


def calculate_crae_crve_revised(vessel_areas, is_artery=True):
    coeff = 0.88 if is_artery else 0.95
    values = sorted(vessel_areas, reverse=True)
    while len(values) > 1:
        values = sorted(values, reverse=True)
        next_values = []
        i = 0
        j = len(values) - 1
        while i < j:
            w1 = values[i]
            w2 = values[j]
            next_values.append(coeff * math.sqrt(w1 ** 2 + w2 ** 2))
            i += 1
            j -= 1
        values = next_values
    return values[0]


def calculate_density_in_c(vessel_mask, c_mask):
    _, vessel_bin = cv2.threshold(vessel_mask, 127, 1, cv2.THRESH_BINARY)
    _, c_bin = cv2.threshold(c_mask, 127, 1, cv2.THRESH_BINARY)
    vessel_in_c = vessel_bin * c_bin
    vessel_pixels = np.sum(vessel_in_c)
    c_pixels = np.sum(c_bin)
    if c_pixels == 0:
        return 0.0
    return vessel_pixels / c_pixels


def calculate_fractal_dimension_skeleton(binary_img):
    if binary_img.max() == 0:
        return 0.0
    _, binary = cv2.threshold(binary_img, 127, 1, cv2.THRESH_BINARY)
    skeleton = skeletonize(binary).astype(np.uint8)
    rows, cols = skeleton.shape
    max_box_size = min(rows, cols) // 2
    box_sizes = []
    box_counts = []
    for box_size in range(1, max_box_size + 1):
        count = 0
        for i in range(0, rows, box_size):
            for j in range(0, cols, box_size):
                i_end = min(i + box_size, rows)
                j_end = min(j + box_size, cols)
                if np.sum(skeleton[i:i_end, j:j_end]) > 0:
                    count += 1
        if count > 0:
            box_sizes.append(math.log(1.0 / box_size))
            box_counts.append(math.log(count))
    if len(box_sizes) < 2:
        return 0.0
    return np.polyfit(box_sizes, box_counts, 1)[0]


def extract_av_masks(av_img):
    r_channel = av_img[:, :, 0]
    g_channel = av_img[:, :, 1]
    b_channel = av_img[:, :, 2]
    artery_mask = np.logical_and(g_channel, ~b_channel).astype(np.uint8) * 255
    vein_mask = np.logical_and(g_channel, ~r_channel).astype(np.uint8) * 255
    return artery_mask, vein_mask


def save_biomarker_txt(av_path, od_path, txt_path, threshold):
    av_img = cv2.imread(str(av_path), cv2.IMREAD_COLOR)
    av_img = cv2.cvtColor(av_img, cv2.COLOR_BGR2RGB)
    od_img = cv2.imread(str(od_path), cv2.IMREAD_GRAYSCALE)
    if av_img is None or od_img is None:
        raise RuntimeError("Failed to read AV or OD image.")
    if av_img.shape[:2] != od_img.shape:
        od_img = cv2.resize(od_img, (av_img.shape[1], av_img.shape[0]))

    av_img = ((av_img.astype(np.float32) / 255.0) > threshold).astype(np.uint8) * 255
    _, od_bin = cv2.threshold(od_img, 200, 255, cv2.THRESH_BINARY)
    od_center, dd = get_od_max_circle(od_bin)
    if dd == 0:
        raise RuntimeError("OD circle not found.")

    _, _, c_mask = generate_annular_masks(av_img, od_center, dd)
    artery_mask, vein_mask = extract_av_masks(av_img)

    top6_artery = get_top_n_vessels_in_c(artery_mask, c_mask, top_n=6)
    top6_vein = get_top_n_vessels_in_c(vein_mask, c_mask, top_n=6)
    crae = calculate_crae_crve_revised(top6_artery, is_artery=True)
    crve = calculate_crae_crve_revised(top6_vein, is_artery=False)
    avr = crae / crve if crve > 0 and crae > 0 else float("inf")
    artery_density = calculate_density_in_c(artery_mask, c_mask)
    vein_density = calculate_density_in_c(vein_mask, c_mask)
    artery_fractal = calculate_fractal_dimension_skeleton(artery_mask)
    vein_fractal = calculate_fractal_dimension_skeleton(vein_mask)

    results = {
        "CRAE": crae,
        "CRVE": crve,
        "AVR": avr,
        "artery_density": artery_density,
        "vein_density": vein_density,
        "artery_fractal_dimension": artery_fractal,
        "vein_fractal_dimension": vein_fractal,
    }
    with open(str(txt_path), "w", encoding="utf-8") as f:
        for key, value in results.items():
            if isinstance(value, float) and math.isinf(value):
                f.write("{} N/A (分母为0)\n".format(key))
            else:
                f.write("{} {:.6f}\n".format(key, float(value)))


def calculate_task3(task2_dir, od_mask_dir, output_dir, threshold):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for av_path in tqdm(sorted(Path(task2_dir).glob("*.png")), desc="Calculating Task3"):
        od_path = Path(od_mask_dir) / av_path.name
        if not od_path.exists():
            print("Warning: missing OD mask for {}, skip".format(av_path.name))
            continue
        try:
            save_biomarker_txt(av_path, od_path, output_dir / (av_path.stem + ".txt"), threshold)
        except Exception as exc:
            print("Warning: failed to calculate {}: {}".format(av_path.name, exc))
            print(traceback.format_exc())


def main():
    args = parse_args()
    configure_tf(args.gpu_id)

    team_dir = Path(args.team_dir)
    task3_dir = team_dir / "Task3"
    od_mask_dir = Path(args.od_mask_dir)

    generate_od_masks(
        image_dir=args.image_dir,
        output_dir=od_mask_dir,
        disc_model_path=Path(args.disc_model),
        mnet_model_path=Path(args.mnet_model),
        reuse=args.reuse_od,
    )
    calculate_task3(args.task2_dir, od_mask_dir, task3_dir, args.threshold)


if __name__ == "__main__":
    main()

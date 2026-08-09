import argparse
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / 'SeqNet-master'))

# Ensure cuDNN from the conda env is discoverable before TF imports
_conda_lib = os.path.join(os.path.dirname(os.path.dirname(os.__file__)), 'lib')
if os.path.isdir(_conda_lib):
    os.environ['LD_LIBRARY_PATH'] = _conda_lib + ':' + os.environ.get('LD_LIBRARY_PATH', '')

import tensorflow as tf

from utils import define_model, crop_prediction
from utils.vessel_postprocess import (
    enhance_connectivity, prune_spurious_bridges, assign_unclassified_av,
)
from utils.av_graph_postprocess import refine_av_by_skeleton
from tensorflow.keras.layers import ReLU
from tqdm import tqdm
import numpy as np
from skimage.transform import resize
import cv2

from PIL import Image


def prob_to_uint8(prob):
    """Keep calibrated probabilities; do NOT min-max stretch."""
    return np.clip(prob * 255.0, 0.0, 255.0).astype(np.uint8)


def resize_prob_map(img, out_size_hw):
    """Resize probability/vessel maps without destroying intensity range."""
    out = resize(np.asarray(img, dtype=np.float32), out_size_hw,
                 preserve_range=True, anti_aliasing=True, order=1)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def process_head(prob_hw, out_size_hw, postprocess=True,
                 high=85, low=20, min_size=6):
    """
    Upsample soft map first, then thin-vessel + connectivity cleanup
    at native resolution.
    """
    u8 = prob_to_uint8(prob_hw)
    u8 = resize_prob_map(u8, out_size_hw)
    if postprocess:
        u8 = enhance_connectivity(u8, high=high, low=low, min_size=min_size)
    return u8


def predict(ACTIVATION='ReLU', dropout=0.1, batch_size=16, repeat=4, minimum_kernel=32,
            epochs=200, iteration=3, crop_size=128, stride_size=16,
            input_path='', output_path='', DATASET='ALL',
            postprocess=True, weights_path=None,
            high=85, low=20, min_size=6, av_graph=False):
    exts = ['png', 'jpg', 'tif', 'bmp', 'gif']

    if not input_path.endswith('/'):
        input_path += '/'
    paths = [input_path + i for i in sorted(os.listdir(input_path)) if i.split('.')[-1] in exts]

    os.makedirs(f"{output_path}/out_seg/", exist_ok=True)
    os.makedirs(f"{output_path}/out_art/", exist_ok=True)
    os.makedirs(f"{output_path}/out_vei/", exist_ok=True)
    os.makedirs(f"{output_path}/out_final/", exist_ok=True)

    activation = globals()[ACTIVATION]
    model = define_model.get_unet(minimum_kernel=minimum_kernel, do=dropout, activation=activation, iteration=iteration)
    model_name = f"Final_Emer_Iteration_{iteration}_cropsize_{crop_size}_epochs_{epochs}"
    print("Model : %s" % model_name)

    if weights_path is None:
        # Prefer topology-finetuned weights if present
        candidates = [
            f"trained_model/NEW_DATA/Topo_Finetune_Iteration_{iteration}_cropsize_{crop_size}.hdf5",
            f"trained_model/NEW_DATA/Finetune_Iteration_{iteration}_cropsize_{crop_size}_epochs_100.hdf5",
        ]
        weights_path = next((p for p in candidates if os.path.exists(p)), None)
    if not weights_path:
        raise FileNotFoundError("No prediction weights found; provide --weights explicitly")
    print(f"Loading weights: {weights_path}")
    model.load_weights(weights_path, by_name=False)

    for i in tqdm(range(len(paths))):
        filename = '.'.join(paths[i].split('/')[-1].split('.')[:-1])
        img = Image.open(paths[i])
        image_size = img.size
        img = np.array(img) / 255.
        img = resize(img, [576, 576])

        patches_pred, new_height, new_width, adjustImg = crop_prediction.get_test_patches(img, crop_size, stride_size)
        preds = model.predict(patches_pred, batch_size=batch_size, verbose=0)

        # segmentation (Vessel)
        pred = preds[iteration]
        pred_patches = crop_prediction.pred_to_patches(pred, crop_size, stride_size)
        pred_imgs = crop_prediction.recompone_overlap(pred_patches, crop_size, stride_size, new_height, new_width)
        pred_imgs = pred_imgs[:, 0:576, 0:576, :]
        pred_seg = process_head(pred_imgs[0, :, :, 0], image_size[::-1],
                                postprocess=postprocess, high=high, low=low, min_size=min_size)
        cv2.imwrite(f"{output_path}/out_seg/{filename}.png", pred_seg)

        # artery
        pred = preds[2 * iteration + 1]
        pred_patches = crop_prediction.pred_to_patches(pred, crop_size, stride_size)
        pred_imgs = crop_prediction.recompone_overlap(pred_patches, crop_size, stride_size, new_height, new_width)
        pred_imgs = pred_imgs[:, 0:576, 0:576, :]
        pred_art = process_head(pred_imgs[0, :, :, 0], image_size[::-1],
                                postprocess=postprocess, high=high, low=low, min_size=min_size)
        cv2.imwrite(f"{output_path}/out_art/{filename}.png", pred_art)

        # vein
        pred = preds[3 * iteration + 2]
        pred_patches = crop_prediction.pred_to_patches(pred, crop_size, stride_size)
        pred_imgs = crop_prediction.recompone_overlap(pred_patches, crop_size, stride_size, new_height, new_width)
        pred_imgs = pred_imgs[:, 0:576, 0:576, :]
        pred_vei = process_head(pred_imgs[0, :, :, 0], image_size[::-1],
                                postprocess=postprocess, high=high, low=low, min_size=min_size)
        cv2.imwrite(f"{output_path}/out_vei/{filename}.png", pred_vei)

        # Cut false A/V side-bridges after per-head connectivity
        if postprocess:
            pred_seg, pred_art, pred_vei = prune_spurious_bridges(
                pred_seg, pred_art, pred_vei)
            # Fill vessel pixels that still lack A/V labels
            pred_seg, pred_art, pred_vei = assign_unclassified_av(
                pred_seg, pred_art, pred_vei)
            cv2.imwrite(f"{output_path}/out_seg/{filename}.png", pred_seg)
            cv2.imwrite(f"{output_path}/out_art/{filename}.png", pred_art)
            cv2.imwrite(f"{output_path}/out_vei/{filename}.png", pred_vei)

        # Skeleton-graph A/V consistency (segment vote + weak-stub resolve)
        if av_graph:
            pred_art, pred_vei, pred_final = refine_av_by_skeleton(
                pred_seg, pred_art, pred_vei)
            pred_seg = pred_final[:, :, 1]
            cv2.imwrite(f"{output_path}/out_seg/{filename}.png", pred_seg)
            cv2.imwrite(f"{output_path}/out_art/{filename}.png", pred_art)
            cv2.imwrite(f"{output_path}/out_vei/{filename}.png", pred_vei)
        else:
            pred_final = np.stack([pred_vei, pred_seg, pred_art], axis=-1)
        cv2.imwrite(f"{output_path}/out_final/{filename}.png", pred_final)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"GPU enabled: {len(gpus)}")
        except RuntimeError as e:
            print(e)
    else:
        print("WARNING: no GPU visible — prediction will be very slow on CPU")

    parser = argparse.ArgumentParser(description='Predict vessel / A-V maps')
    parser.add_argument('--input', '-i', help="(Required) Path of input dir")
    parser.add_argument('--output', '-o', help="(Optional) Path of output dir")
    parser.add_argument('--weights', '-w', default=None, help='Optional weights path')
    parser.add_argument('--no-postprocess', action='store_true',
                        help='Disable topology reconnection postprocess')
    parser.add_argument('--stride', type=int, default=16,
                        help='Patch stride (smaller = smoother, slower). Default 16')
    parser.add_argument('--high', type=int, default=85,
                        help='Hysteresis high threshold (0-255). Lower keeps more thin vessels')
    parser.add_argument('--low', type=int, default=20,
                        help='Soft/low threshold (0-255). Lower keeps more capillaries')
    parser.add_argument('--min-size', type=int, default=6,
                        help='Drop components smaller than this (pixels)')
    parser.add_argument('--av-graph', action='store_true',
                        help='Enable conservative skeleton-graph A/V cleanup '
                             '(off by default; only fixes weak/short stubs)')
    args = parser.parse_args()

    if not args.input:
        print('Please specify the input dir with -i')
        exit(1)

    input_path = args.input
    if not args.output:
        output_path = './output/'
    else:
        output_path = args.output
        if output_path.endswith('/'):
            output_path = output_path[:-1]

    predict(batch_size=16, epochs=200, iteration=3, stride_size=args.stride, crop_size=128,
            input_path=input_path, output_path=output_path,
            postprocess=not args.no_postprocess, weights_path=args.weights,
            high=args.high, low=args.low, min_size=args.min_size,
            av_graph=args.av_graph)

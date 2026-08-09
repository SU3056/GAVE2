#!/usr/bin/env python
"""Apply skeleton-graph A/V consistency refinement to a prediction folder."""
import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / 'SeqNet-master'))

from utils.av_graph_postprocess import refine_folder


def main():
    p = argparse.ArgumentParser(description='Skeleton-graph A/V postprocess')
    p.add_argument('--input', required=True, help='Prediction folder with out_seg/out_art/out_vei')
    p.add_argument('--output', default=None, help='Output folder (default: <input>_avgraph)')
    p.add_argument('--vessel-thr', type=int, default=127)
    p.add_argument('--soft-thr', type=int, default=40)
    p.add_argument('--conf-margin', type=float, default=25.0,
                   help='Only fix segments with |art-vei| below this')
    p.add_argument('--short-len', type=int, default=20,
                   help='Segments at or below this length are candidates to fix')
    p.add_argument('--neighbor-margin', type=float, default=30.0)
    p.add_argument('--dilate-radius', type=int, default=2)
    p.add_argument('--intensity-floor', type=int, default=0)
    args = p.parse_args()

    out = refine_folder(
        args.input,
        args.output,
        vessel_thr=args.vessel_thr,
        soft_thr=args.soft_thr,
        conf_margin=args.conf_margin,
        short_len=args.short_len,
        neighbor_margin=args.neighbor_margin,
        dilate_radius=args.dilate_radius,
        intensity_floor=args.intensity_floor,
    )
    print(f'Done -> {out}')


if __name__ == '__main__':
    main()

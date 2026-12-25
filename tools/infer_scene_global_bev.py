#!/usr/bin/env python
"""Run MapTracker inference on one nuScenes scene and generate global BEV result.

The script:
1. Builds the configured test dataset and keeps only the requested scene.
2. Runs sequential streaming inference with the trained checkpoint.
3. Saves denormalized per-frame predictions as pos_predictions_*.pkl.
4. Calls tools/visualization/vis_global.py to transform predictions by ego pose
   and render global merged / unmerged BEV maps.
"""
import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'plugin/configs/maptracker/nuscenes_oldsplit/maptracker_nusc_oldsplit_5frame_span10_stage3_joint_finetune.py'
DEFAULT_CKPT = ROOT / 'work_dirs/pretrained_ckpts/maptracker_nusc_oldsplit_5frame_span10_stage3_joint_finetune/latest.pth'


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(DEFAULT_CONFIG), help='model config')
    parser.add_argument('--checkpoint', default=str(DEFAULT_CKPT), help='checkpoint .pth')
    parser.add_argument('--scene', default='scene-0519', help='scene name')
    parser.add_argument('--out-dir', default=str(ROOT / 'infer_results'), help='output root directory')
    parser.add_argument('--gpu', type=int, default=0, help='GPU id')
    return parser.parse_args()


def main():
    args = parse_args()
    os.chdir(ROOT)
    # Make plugin modules importable and register custom classes.
    sys.path.insert(0, str(ROOT))
    import plugin  # noqa: F401

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True

    print(f'[1/4] Building dataset and filtering scene={args.scene}', flush=True)
    dataset = build_dataset(cfg.data.test)
    scene_samples = [s for s in dataset.samples if s.get('scene_name') == args.scene]
    if len(scene_samples) == 0:
        raise RuntimeError(f'No samples found for scene {args.scene}')
    dataset.samples = scene_samples
    dataset.idx2token = {i: s['token'] for i, s in enumerate(dataset.samples)}
    dataset.token2idx = {v: k for k, v in dataset.idx2token.items()}
    dataset._set_sequence_info()
    dataset._set_sequence_group_flag()
    print(f'      frames={len(dataset.samples)}', flush=True)

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=partial(collate, samples_per_gpu=1),
    )

    print(f'[2/4] Loading checkpoint: {args.checkpoint}', flush=True)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        model = MMDataParallel(model, device_ids=[args.gpu])
    else:
        model = MMDataParallel(model.cpu(), device_ids=[])
    model.eval()

    roi_size = torch.tensor(cfg.roi_size).numpy()
    origin = torch.tensor(cfg.pc_range[:2]).numpy()
    out_root = Path(args.out_dir)
    scene_out = out_root / args.scene
    scene_out.mkdir(parents=True, exist_ok=True)

    print('[3/4] Running sequential streaming inference', flush=True)
    all_pos_results = []
    all_res = []
    t0 = time.time()
    for frame_idx, batch in enumerate(loader):
        with torch.no_grad():
            res = model(return_loss=False, rescale=True, **batch)
        pred = res[0]
        all_res.append(pred)
        pos = pred['pos_results']
        pos_vectors = pos['vectors']
        if len(pos_vectors) > 0:
            pos_vectors = pos_vectors.reshape(pos_vectors.shape[0], -1, 2)
            pos_vectors = (pos_vectors * roi_size + origin).reshape(pos_vectors.shape[0], -1)
        save_pos = {
            'vectors': pos_vectors,
            'labels': pos['labels'],
            'scores': pos['scores'],
            'scene_name': pos['scene_name'],
            'local_idx': pos['local_idx'],
            'global_ids': pos['global_ids'],
            'meta': pred['meta'],
        }
        all_pos_results.append(save_pos)
        if frame_idx % 10 == 0 or frame_idx == len(dataset.samples) - 1:
            print(f'      frame {frame_idx + 1}/{len(dataset.samples)} '
                  f'(preds={len(save_pos["labels"])})', flush=True)
    infer_time = time.time() - t0

    # Save the same style of pos_predictions as BaseMapDataset.format_results.
    pos_pkl = scene_out / 'pos_predictions_infer.pkl'
    with open(pos_pkl, 'wb') as f:
        pickle.dump(all_pos_results, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Basic self-check and summary.
    local_idxs = [int(x['local_idx']) for x in all_pos_results]
    pred_counts = [len(x['labels']) for x in all_pos_results]
    gid_keys = set()
    for x in all_pos_results:
        for l, g in zip(x['labels'], x['global_ids']):
            gid_keys.add((int(l), int(g)))
    summary = {
        'config': str(args.config),
        'checkpoint': str(args.checkpoint),
        'scene': args.scene,
        'num_frames': len(all_pos_results),
        'local_idx_contiguous': local_idxs == list(range(len(all_pos_results))),
        'total_predictions': int(sum(pred_counts)),
        'mean_predictions_per_frame': float(sum(pred_counts) / max(len(pred_counts), 1)),
        'unique_label_global_id_pairs': len(gid_keys),
        'inference_seconds': round(infer_time, 2),
        'pos_predictions_path': str(pos_pkl),
    }

    print('[4/4] Generating global BEV visualization via vis_global.py', flush=True)
    vis_cmd = [
        sys.executable,
        str(ROOT / 'tools/visualization/vis_global.py'),
        str(args.config),
        '--out_dir', str(out_root),
        '--data_path', str(pos_pkl),
        '--option', 'vis-pred',
        '--scene_id', args.scene,
        '--per_frame_result', '0',
    ]
    subprocess.run(vis_cmd, cwd=str(ROOT), check=True)

    # Expose intuitive aliases for the global BEV result.
    for src_name, dst_name in [
        ('pred_merged.png', 'global_bev_merged.png'),
        ('pred_unmerged.png', 'global_bev_unmerged.png'),
        ('pred_comb.png', 'global_bev_comb.png'),
    ]:
        src = scene_out / src_name
        if src.exists():
            (scene_out / dst_name).write_bytes(src.read_bytes())

    summary['global_bev_merged_path'] = str(scene_out / 'global_bev_merged.png')
    summary['global_bev_unmerged_path'] = str(scene_out / 'global_bev_unmerged.png')
    summary['global_bev_comb_path'] = str(scene_out / 'global_bev_comb.png')
    summary['overall_pass'] = bool(
        summary['local_idx_contiguous']
        and summary['num_frames'] > 0
        and (scene_out / 'global_bev_merged.png').exists()
        and (scene_out / 'global_bev_merged.png').stat().st_size > 0
    )
    with open(scene_out / 'inference_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2), flush=True)
    print('OVERALL:', 'PASS' if summary['overall_pass'] else 'FAIL', flush=True)


if __name__ == '__main__':
    main()

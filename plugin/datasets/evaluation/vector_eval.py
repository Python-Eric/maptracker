from functools import partial
import numpy as np
from multiprocessing import Pool
from mmdet3d.datasets import build_dataset, build_dataloader
import mmcv
from .AP import instance_match, average_precision
from .distance import set_map_eval_device
import prettytable
from time import time
from functools import cached_property
from shapely.geometry import LineString
from numpy.typing import NDArray
from typing import Dict, List, Optional
from logging import Logger
from mmcv import Config
from copy import deepcopy
import os

INTERP_NUM = 200 # number of points to interpolate during evaluation
THRESHOLDS = [0.5, 1.0, 1.5] # AP thresholds
N_WORKERS = 16 # num workers to parallel
SAMPLE_DIST = 0.15


def interp_line_numpy(vector, num_pts):
    """Vectorized polyline interpolation equivalent to shapely.

    Replaces the slow per-point `LineString.interpolate` loop with a numpy
    implementation (about 45x faster) and supports 2D or 3D polylines.
    """
    p_all = np.asarray(vector)
    if p_all.ndim != 2:
        p_all = p_all.reshape(len(p_all), -1)
    dims = p_all.shape[-1] if p_all.shape[-1] > 0 else 2
    # Parameterization uses xy, same as shapely 2D; z is interpolated by t.
    p = p_all[:, :2]
    if len(p) < 2:
        if len(p) == 0:
            first = np.zeros((dims,), dtype=float)
        else:
            first = p_all[0].astype(float)
        return np.tile(first, (num_pts, 1)).astype(float)
    segs = np.diff(p, axis=0)
    seglen = np.linalg.norm(segs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    total = cum[-1]
    if total < 1e-9:
        return np.tile(p_all[0], (num_pts, 1)).astype(float)
    d = np.linspace(0, total, num_pts)
    seg_i = np.clip(np.searchsorted(cum, d, side='right') - 1,
                    0, len(segs) - 1)
    t = (d - cum[seg_i]) / np.maximum(seglen[seg_i], 1e-9)
    t = t[:, None]
    return (p_all[seg_i] * (1 - t) + p_all[seg_i + 1] * t).astype(float)


def resolve_gpu_device(gpu_device=None):
    """Resolve GPU device used by map evaluation.

    Priority: explicit argument > MAP_EVAL_DEVICE env var > auto-detect CUDA.
    A value < 0 forces CPU (returns None).
    """
    import torch
    if gpu_device is not None:
        return gpu_device if gpu_device >= 0 else None
    env = os.environ.get('MAP_EVAL_DEVICE', None)
    if env is not None:
        try:
            dev = int(env)
            return dev if dev >= 0 else None
        except ValueError:
            return None
    try:
        if torch.cuda.is_available():
            return torch.cuda.current_device()
    except Exception:
        pass
    return None


def _evaluate_single_impl(pred_vectors, scores, groundtruth, thresholds,
                          metric='metric'):
    """Single-frame matching for one class (picklable, no evaluator state)."""
    pred_lines = []
    pred_dims = None
    for vector in pred_vectors:
        vector = np.asarray(vector)
        if pred_dims is None and vector.ndim == 2:
            pred_dims = vector.shape[-1]
        pred_lines.append(interp_line_numpy(vector, INTERP_NUM))

    gt_lines = []
    gt_dims = None
    for vector in groundtruth:
        vector = np.asarray(vector)
        if gt_dims is None and vector.ndim == 2:
            gt_dims = vector.shape[-1]
        gt_lines.append(interp_line_numpy(vector, INTERP_NUM))

    coords_dim = pred_dims if pred_dims is not None else (
        gt_dims if gt_dims is not None else 2)
    if pred_lines:
        pred_lines = np.stack(pred_lines)
    else:
        pred_lines = np.zeros((0, INTERP_NUM, coords_dim))
    if gt_lines:
        gt_lines = np.stack(gt_lines)
    else:
        gt_lines = np.zeros((0, INTERP_NUM, coords_dim))

    scores = np.asarray(scores)
    tp_fp_list = instance_match(pred_lines, scores, gt_lines, thresholds, metric)

    tp_fp_score_by_thr = {}
    for i, thr in enumerate(thresholds):
        tp, fp = tp_fp_list[i]
        tp_fp_score_by_thr[thr] = np.hstack(
            [tp[:, None], fp[:, None], scores[:, None]])
    return tp_fp_score_by_thr


class VectorEvaluate(object):
    """Evaluator for vectorized map.

    Args:
        dataset_cfg (Config): dataset cfg for gt
        n_workers (int): num workers to parallel
    """

    def __init__(self, dataset_cfg: Config, n_workers: int=N_WORKERS,
                 gpu_device=None) -> None:
        self.dataset = build_dataset(dataset_cfg)
        self.cat2id = self.dataset.cat2id
        self.id2cat = {v: k for k, v in self.cat2id.items()}
        self.gpu_device = resolve_gpu_device(gpu_device)
        if self.gpu_device is not None:
            set_map_eval_device(self.gpu_device)
            # CUDA cannot be used in forked worker processes.
            n_workers = 0
        else:
            set_map_eval_device(None)
        self.n_workers = n_workers
        self.new_split = 'newsplit' in self.dataset.ann_file
        self.roi_size = self.dataset.roi_size
        if self.roi_size == (60, 30):
            self.thresholds = [0.5, 1.0, 1.5]
        elif self.roi_size == (100, 50):
            self.thresholds = [1.0, 1.5, 2.0]
        
    @cached_property
    def gts(self) -> Dict[str, Dict[int, List[NDArray]]]:
        roi_size = self.dataset.roi_size
        if 'av2' in self.dataset.ann_file:
            dataset = 'av2'
        else:
            dataset = 'nusc'
        if self.new_split:
            tmp_file = f'./tmp_gts_{dataset}_{roi_size[0]}x{roi_size[1]}_newsplit.pkl'
        else:
            tmp_file = f'./tmp_gts_{dataset}_{roi_size[0]}x{roi_size[1]}.pkl'
        if os.path.exists(tmp_file):
            print(f'loading cached gts from {tmp_file}')
            gts = mmcv.load(tmp_file)
            return gts
        
        print('collecting gts...')
        gts = {}
        self.dataloader = build_dataloader(
            self.dataset, samples_per_gpu=1, workers_per_gpu=self.n_workers, shuffle=False, dist=False)
        pbar = mmcv.ProgressBar(len(self.dataloader))
        for data in self.dataloader:
            token = deepcopy(data['img_metas'].data[0][0]['token'])
            gt = deepcopy(data['vectors'].data[0][0])
            gts[token] = gt
            pbar.update()
            del data # avoid dataloader memory crash
        
        if not os.path.exists(tmp_file):
            print(f"saving gt to {tmp_file}")
            mmcv.dump(gts, tmp_file)
        return gts
    
    def interp_fixed_num(self,
                         vector: NDArray,
                         num_pts: int) -> NDArray:
        ''' Interpolate a polyline with numpy (equivalent to shapely).

        Args:
            vector (array): line coordinates, shape (M, 2)
            num_pts (int):

        Returns:
            sampled_points (array): interpolated coordinates
        '''
        return interp_line_numpy(vector, num_pts)
    
    def interp_fixed_dist(self, 
                          vector: NDArray,
                          sample_dist: float) -> NDArray:
        ''' Interpolate a line at fixed interval.
        
        Args:
            vector (LineString): vector
            sample_dist (float): sample interval
        
        Returns:
            points (array): interpolated points, shape (N, 2)
        '''
        line = LineString(vector)
        distances = list(np.arange(sample_dist, line.length, sample_dist))
        # make sure to sample at least two points when sample_dist > line.length
        distances = [0,] + distances + [line.length,] 
        
        sampled_points = np.array([list(line.interpolate(distance).coords)
                                for distance in distances]).squeeze()
        
        return sampled_points

    def _evaluate_single(self,
                         pred_vectors: List,
                         scores: List,
                         groundtruth: List,
                         thresholds: List,
                         metric: str='metric') -> Dict[int, NDArray]:
        ''' Do single-frame matching for one class.

        Args:
            pred_vectors (List): List[vector(ndarray) (different length)],
            scores (List): List[score(float)]
            groundtruth (List): List of vectors
            thresholds (List): List of thresholds

        Returns:
            tp_fp_score_by_thr (Dict): matching results at different thresholds
                e.g. {0.5: (M, 2), 1.0: (M, 2), 1.5: (M, 2)}
        '''
        return _evaluate_single_impl(
            pred_vectors, scores, groundtruth, thresholds, metric)
        
    def evaluate(self, 
                 result_path: str, 
                 metric: str='chamfer', 
                 logger: Optional[Logger]=None) -> Dict[str, float]:
        ''' Do evaluation for a submission file and print evalution results to `logger` if specified.
        The submission will be aligned by tokens before evaluation. We use multi-worker to speed up.
        
        Args:
            result_path (str): path to submission file
            metric (str): distance metric. Default: 'chamfer'
            logger (Logger): logger to print evaluation result, Default: None
        
        Returns:
            new_result_dict (Dict): evaluation results. AP by categories.
        '''
        
        results = mmcv.load(result_path)
        results = results['results']
        
        # re-group samples and gt by label
        samples_by_cls = {label: [] for label in self.id2cat.keys()}
        num_gts = {label: 0 for label in self.id2cat.keys()}
        num_preds = {label: 0 for label in self.id2cat.keys()}

        # align by token
        for token, gt in self.gts.items():
            if token in results.keys():
                pred = results[token]
            else:
                pred = {'vectors': [], 'scores': [], 'labels': []}
            
            # for every sample
            vectors_by_cls = {label: [] for label in self.id2cat.keys()}
            scores_by_cls = {label: [] for label in self.id2cat.keys()}

            for i in range(len(pred['labels'])):
                # i-th pred line in sample
                label = pred['labels'][i]
                vector = pred['vectors'][i]
                score = pred['scores'][i]

                vectors_by_cls[label].append(vector)
                scores_by_cls[label].append(score)

            for label in self.id2cat.keys():
                gt_label = gt[label] if label in gt else []
                new_sample = (vectors_by_cls[label], scores_by_cls[label], gt_label)
                num_gts[label] += len(gt_label)
                num_preds[label] += len(scores_by_cls[label])
                samples_by_cls[label].append(new_sample)

        result_dict = {}

        print(f'\nevaluating {len(self.id2cat)} categories...')
        if self.gpu_device is not None:
            print(f'using GPU {self.gpu_device} for chamfer matching, '
                  f'single process (n_workers=0)')
        start = time()
        pool = Pool(self.n_workers) if self.n_workers > 0 else None

        sum_mAP = 0
        pbar = mmcv.ProgressBar(len(self.id2cat))
        for label in self.id2cat.keys():
            samples = samples_by_cls[label] # List[(pred_lines, scores, gts)]
            result_dict[self.id2cat[label]] = {
                'num_gts': num_gts[label],
                'num_preds': num_preds[label]
            }
            sum_AP = 0

            # Top-level picklable function: avoid serialising the whole
            # evaluator (dataset + cached gts) for every worker task.
            fn = partial(_evaluate_single_impl, thresholds=self.thresholds,
                         metric=metric)
            if pool is not None:
                tpfp_score_list = pool.starmap(fn, samples)
            else:
                tpfp_score_list = []
                for sample in samples:
                    tpfp_score_list.append(fn(*sample))
            
            for thr in self.thresholds:
                tp_fp_score = [i[thr] for i in tpfp_score_list]
                tp_fp_score = np.vstack(tp_fp_score) # (num_dets, 3)
                sort_inds = np.argsort(-tp_fp_score[:, -1])

                tp = tp_fp_score[sort_inds, 0] # (num_dets,)
                fp = tp_fp_score[sort_inds, 1] # (num_dets,)
                tp = np.cumsum(tp, axis=0)
                fp = np.cumsum(fp, axis=0)
                eps = np.finfo(np.float32).eps
                recalls = tp / np.maximum(num_gts[label], eps)
                precisions = tp / np.maximum((tp + fp), eps)

                AP = average_precision(recalls, precisions, 'area')
                sum_AP += AP
                result_dict[self.id2cat[label]].update({f'AP@{thr}': AP})

            pbar.update()
            
            AP = sum_AP / len(self.thresholds)
            sum_mAP += AP

            result_dict[self.id2cat[label]].update({f'AP': AP})
        
        if pool is not None:
            pool.close()
            pool.join()
        
        mAP = sum_mAP / len(self.id2cat.keys())
        result_dict.update({'mAP': mAP})
        
        print(f"finished in {time() - start:.2f}s")

        # print results
        table = prettytable.PrettyTable(['category', 'num_preds', 'num_gts'] + 
                [f'AP@{thr}' for thr in self.thresholds] + ['AP'])
        for label in self.id2cat.keys():
            table.add_row([
                self.id2cat[label], 
                result_dict[self.id2cat[label]]['num_preds'],
                result_dict[self.id2cat[label]]['num_gts'],
                *[round(result_dict[self.id2cat[label]][f'AP@{thr}'], 4) for thr in self.thresholds],
                round(result_dict[self.id2cat[label]]['AP'], 4),
            ])
        
        from mmcv.utils import print_log
        print_log('\n'+str(table), logger=logger)
        mAP_normal = 0
        for label in self.id2cat.keys():
            for thr in self.thresholds:
                mAP_normal += result_dict[self.id2cat[label]][f'AP@{thr}']
        mAP_normal = mAP_normal / (len(self.id2cat) * len(self.thresholds))

        print_log(f'mAP_normal = {mAP_normal:.4f}\n', logger=logger)
        # print_log(f'mAP_hard = {mAP_easy:.4f}\n', logger=logger)

        new_result_dict = {}
        for name in self.cat2id:
            new_result_dict[name] = result_dict[name]['AP']

        return new_result_dict
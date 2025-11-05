import multiprocessing
from collections import Counter
from functools import partial
from mmengine.config import Config
from mmdet3d.registry import DATASETS
from mmengine.registry import init_default_scope
import tqdm
import numpy as np

# Load config
cfg = Config.fromfile('configs_driving/BEVFusion/test_eval_di_dusk_bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-driving-3d.py')
init_default_scope('mmdet3d')

# Build dataset (same as used in training)
dataset = DATASETS.build(cfg.train_dataloader.dataset)

# Function to process a single sample
def process_sample(idx, dataset, class_names):
    sample = dataset[idx]
    data_sample = sample['data_samples']
    if not hasattr(data_sample, 'gt_instances_3d'):
        return None  # skip if no GT
    labels = data_sample.gt_instances_3d.labels_3d.numpy()
    counts = Counter()
    for label in labels:
        class_name = class_names[label]
        counts[class_name] += 1
    return counts

# Prepare parallel pool
num_workers = min(multiprocessing.cpu_count(), 32)  # adjust as needed
class_names = dataset.metainfo['classes']

with multiprocessing.Pool(num_workers) as pool:
    results = list(tqdm.tqdm(
        pool.imap(partial(process_sample, dataset=dataset, class_names=class_names), range(len(dataset))),
        total=len(dataset)
    ))

# Combine results
final_counts = Counter()
has_gt = False
for res in results:
    if res is not None:
        has_gt = True
        final_counts.update(res)

if not has_gt:
    print("⚠️ This dataset has no ground-truth labels (likely a test set).")
else:
    print("Remaining instances after filtering:")
    for cls in class_names:
        print(f"{cls:12s}: {final_counts[cls]}")

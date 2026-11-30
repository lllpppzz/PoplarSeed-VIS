"""Compare PoplarSeed-VIS masks and all 92 phenotypes across foreground cutoffs."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image


def load_core(dataset):
    global root, core, descriptors
    root = Path(dataset)
    sys.path.insert(0, str(root / 'code'))
    import phenotype_core
    core = phenotype_core
    descriptors = json.loads((root / 'data/feature_groups.json').read_text())['Combined']
    cv2.setNumThreads(1)


def measure(rgb, gray, mask):
    values = {
        **core.morphology(mask),
        **core.color_features(rgb, mask),
        **core.texture_features(gray, mask),
    }
    return np.array([values[key] for key in descriptors])


def evaluate(job):
    image, thresholds = job
    rgb = core.read_rgb(root / image['image_path'])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    baseline, _ = core.segment_seed(rgb, threshold=8)
    with Image.open(root / image['mask_path']) as png:
        if not np.array_equal(baseline, np.asarray(png) != 0):
            raise RuntimeError(f"Baseline mask differs from archive for {image['seed_id']}")
    values = measure(rgb, gray, baseline)
    features_by_mask = {baseline.tobytes(): values}
    records = []
    for threshold in thresholds:
        mask, qc = core.segment_seed(rgb, threshold=threshold)
        pixels = mask.tobytes()
        if pixels not in features_by_mask:
            features_by_mask[pixels] = measure(rgb, gray, mask)
        v = features_by_mask[pixels]
        intersection = np.count_nonzero(mask & baseline)
        union = np.count_nonzero(mask | baseline)
        row = {
            'seed_id': image['seed_id'], 'material': image['material'],
            'batch': image['batch'], 'threshold': threshold,
            'intersection_px': intersection, 'union_px': union,
            'base_mask_area_px': int(baseline.sum()), 'mask_area_px': int(mask.sum()),
            'added_px': int(np.count_nonzero(mask & ~baseline)),
            'removed_px': int(np.count_nonzero(baseline & ~mask)),
            'IoU': intersection / union, 'Dice': 2 * intersection / (mask.sum() + baseline.sum()),
            'qc_flag': qc['qc_flag']
        }
        records.append((row, v - values))
    return image['seed_id'], values, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='Unpacked Supplementary Data S1')
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--thresholds', type=int, nargs='+', default=[4, 6, 10, 12],
                        help='8 is the reference. Default includes a wider perturbation at 4 and 12.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    load_core(args.dataset)
    manifest = pd.read_csv(root / 'data/image_manifest.csv')
    features = pd.read_csv(root / 'data/seed_features.csv').set_index('seed_id')
    if not manifest.seed_id.is_unique or not features.index.is_unique:
        raise ValueError('Duplicate seed IDs')
    if set(manifest.seed_id) != set(features.index) or len(descriptors) != 92:
        raise ValueError('Feature archive does not match image manifest')
    records = []
    deltas = []
    max_archive_difference = np.zeros(len(descriptors))
    jobs = [(image, args.thresholds) for image in manifest.to_dict('records')]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=load_core,
                             initargs=(args.dataset,)) as pool:
        for seed_id, values, perturbations in pool.map(evaluate, jobs, chunksize=8):
            saved = features.loc[seed_id, descriptors].to_numpy(dtype=float)
            np.testing.assert_allclose(values, saved, rtol=1e-10, atol=1e-10,
                                       err_msg=f'Archived descriptor check: {seed_id}')
            max_archive_difference = np.maximum(max_archive_difference, abs(values - saved))
            for row, delta in perturbations:
                records.append(row)
                deltas.append(delta)
    changes = pd.DataFrame(deltas, columns=descriptors)
    masks = pd.DataFrame(records)
    if not np.isfinite(changes.to_numpy()).all():
        raise ValueError('Nonfinite phenotype changes')
    for key in ['length_mm', 'width_mm', 'area_mm2', 'circularity']:
        masks['delta_' + key] = changes[key]
    masks.to_csv(args.output / 'threshold_seed_comparisons.csv', index=False)
    pd.concat([masks[['seed_id','threshold']], changes], axis=1).to_csv(
        args.output / 'threshold_descriptor_changes.csv.gz', index=False, compression='gzip')
    mask_summaries, trait_summaries = [], []
    for threshold, group in masks.groupby('threshold', sort=True):
        subsets = [('All', group), *group.groupby('material', sort=True)]
        for material, sample in subsets:
            row = dict(threshold=threshold, material=material, n=len(sample),
                       identical_masks=int((sample.IoU == 1).sum()),
                       qc_flags=int(sample.qc_flag.sum()))
            for key in ['IoU', 'Dice']:
                v = sample[key]
                for label, result in [('mean',v.mean()),('min',v.min()),('p05',v.quantile(.05)),
                                      ('median',v.median()),('max',v.max())]:
                    row[f'{key}_{label}'] = result
            for key in ['length_mm', 'width_mm', 'area_mm2', 'circularity']:
                v = sample['delta_' + key]
                for label, result in [('mean_signed',v.mean()),('mean_abs',v.abs().mean()),
                                      ('median_abs',v.abs().median()),('p95_abs',v.abs().quantile(.95)),
                                      ('p99_abs',v.abs().quantile(.99)),('max_abs',v.abs().max())]:
                    row[f'{key}_{label}'] = result
            mask_summaries.append(row)
            for key in descriptors:
                signed = changes.loc[sample.index, key]
                absolute = signed.abs()
                trait_summaries.append(dict(threshold=threshold, material=material, descriptor=key,
                    n=len(signed), mean_signed=signed.mean(), mean_abs=absolute.mean(),
                    median_abs=absolute.median(), p95_abs=absolute.quantile(.95),
                    max_abs=absolute.max(), changed=int((absolute>1e-12).sum())))
    pd.DataFrame(mask_summaries).to_csv(args.output / 'threshold_summary_by_material.csv', index=False)
    pd.DataFrame(trait_summaries).to_csv(args.output / 'threshold_92_descriptor_summary.csv', index=False)
    validation = dict(n_images=len(manifest), n_materials=manifest.material.nunique(),
        n_batches=manifest.batch.nunique(), reference_cutoff=8, cutoffs=args.thresholds,
        matching_archived_reference_masks=len(manifest),
        max_abs_vs_archived_92_descriptors=float(max_archive_difference.max()),
        max_abs_by_descriptor=dict(zip(descriptors, max_archive_difference)),
        archived_core_sha256=hashlib.sha256((root/'code/phenotype_core.py').read_bytes()).hexdigest())
    (args.output / 'baseline_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(f"Validated {len(manifest)} masks and {len(descriptors)} descriptors per image.")


if __name__ == '__main__':
    main()

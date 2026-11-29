"""
utils.py - shared helper functions for the YOLO part of the project (SEA710, Group 2).

Used by
    yolo/YOLO_NEU_DET_Training.ipynb   steel surface defects (NEU-DET)
    yolo/tile_yolo.ipynb               MVTec AD, category tile

Nothing here runs on its own. A notebook loads it like this (after mounting Drive):

    import sys
    sys.path.append('/content/drive/MyDrive/SEA700/Project/yolo')
    import utils

All paths are arguments, with defaults for the Google Drive / Colab layout we use.
`ultralytics` is imported inside the functions that need it, so install it first
(`!pip install -q ultralytics`) in the notebook before calling them.

Contents
    1. Settings
    2. Looking at YOLO datasets          (summarize_yolo_dataset, draw_yolo_labels, show_predictions,
                                          plot_training_curves)
    3. Running and logging experiments   (run_experiment, make_neu_subset)
    4. MVTec tile                        (mask_to_boxes, build_tile_split, score_test_images,
                                          image_auroc, make_tile_subset, run_tile_limited,
                                          run_tile_split, time_inference)
"""
import csv
import glob
import math
import os
import random
import shutil

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

# ----------------------------------------------------------------------------------------
# 1. Settings (change here only if the folder layout changes)
# ----------------------------------------------------------------------------------------
DRIVE_ROOT = '/content/drive/MyDrive/SEA700'
RESULTS_DIR = f'{DRIVE_ROOT}/Project/results'               # kept on Drive, survives the session
RUNS_DIR = '/content/runs'                                  # Colab local disk, wiped after the session
TILE_ROOT = f'{DRIVE_ROOT}/Data/AnamolyDetectionSet/tile/tile'   # note the spelling "Anamoly"
TILE_DEFECT_TYPES = ['crack', 'glue_strip', 'gray_stroke', 'oil', 'rough']
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


# ----------------------------------------------------------------------------------------
# 2. Looking at YOLO datasets
# ----------------------------------------------------------------------------------------
def load_names(data_yaml):
    """Class names from a data.yaml, as a dict {id: name}."""
    names = yaml.safe_load(open(data_yaml))['names']
    return dict(enumerate(names)) if isinstance(names, list) else names


def list_images(folder):
    """Sorted image file names in a folder."""
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS))


def summarize_yolo_dataset(data_dir, splits=('train', 'val', 'test')):
    """Print image / label counts per split and return a table of boxes per class per split."""
    for s in splits:
        n_img = len(list_images(f'{data_dir}/images/{s}'))
        n_lbl = len(glob.glob(f'{data_dir}/labels/{s}/*.txt'))
        print(f'{s:6s} images: {n_img:5d}   labels: {n_lbl:5d}')
    names = load_names(f'{data_dir}/data.yaml')
    table = {}
    for s in splits:
        counts = dict.fromkeys(names.values(), 0)
        for path in glob.glob(f'{data_dir}/labels/{s}/*.txt'):
            for line in open(path):
                if line.strip():
                    counts[names[int(line.split()[0])]] += 1
        table[s] = counts
    return pd.DataFrame(table)


def draw_yolo_labels(data_dir, split='train', n=6, seed=1, names=None, thickness=2):
    """Draw the label boxes on n random images, to check the labels by eye."""
    files = list_images(f'{data_dir}/images/{split}')
    random.Random(seed).shuffle(files)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, f in zip(axes.flat, files[:n]):
        img = cv2.imread(f'{data_dir}/images/{split}/{f}')
        h, w = img.shape[:2]
        n_boxes = 0
        for line in open(f'{data_dir}/labels/{split}/{os.path.splitext(f)[0]}.txt'):
            if not line.strip():
                continue
            c, xc, yc, bw, bh = line.split()
            xc, yc, bw, bh = map(float, (xc, yc, bw, bh))
            x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)       # fractions -> pixel corners
            x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), thickness)
            if names:
                cv2.putText(img, names[int(c)], (x1, max(y1 - 5, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            n_boxes += 1
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f'{f}  ({n_boxes} box)')
        ax.axis('off')
    plt.tight_layout()
    plt.show()


def show_predictions(model, data_dir, split='test', n=6, seed=3, conf=0.25):
    """Run a trained YOLO model on n random images of a split and draw what it predicts."""
    files = list_images(f'{data_dir}/images/{split}')
    random.Random(seed).shuffle(files)
    files = [f'{data_dir}/images/{split}/{f}' for f in files[:n]]
    results = model.predict(files, conf=conf, verbose=False)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, r, f in zip(axes.flat, results, files):
        ax.imshow(cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB))
        ax.set_title(os.path.basename(f))
        ax.axis('off')
    plt.tight_layout()
    plt.show()


def plot_training_curves(run_dir):
    """Loss and validation curves from the results.csv that YOLO writes during training."""
    df = pd.read_csv(f'{run_dir}/results.csv')
    df.columns = df.columns.str.strip()          # the column names have stray spaces
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for col, label in [('train/box_loss', 'box'), ('train/cls_loss', 'class'), ('train/dfl_loss', 'dfl')]:
        axes[0].plot(df['epoch'], df[col], label=label)
    axes[0].set_title('Training loss (lower is better)')
    for col, label in [('metrics/mAP50(B)', 'mAP50'), ('metrics/mAP50-95(B)', 'mAP50-95')]:
        axes[1].plot(df['epoch'], df[col], label=label)
    axes[1].set_title('Validation score (higher is better)')
    for ax in axes:
        ax.set_xlabel('epoch')
        ax.legend()
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------------
# 3. Running and logging experiments (NEU-DET)
# ----------------------------------------------------------------------------------------
def save_runs_to_drive(run_names, runs_dir=RUNS_DIR, results_dir=RESULTS_DIR):
    """Copy run folders from Colab's local disk to Drive (an older copy is replaced)."""
    for folder in run_names:
        dst = f'{results_dir}/{folder}'
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(f'{runs_dir}/{folder}', dst)
        print('Saved:', dst)


def log_run(run_name, model_name, metrics, names, epochs, seed, imgsz=640, batch=16,
            results_dir=RESULTS_DIR):
    """Add one row to results/run_log.csv (replaces the row if the run name is already there).
    `metrics` is what model.val() returned."""
    row = {'run_name': run_name, 'model': model_name, 'epochs': epochs,
           'imgsz': imgsz, 'batch': batch, 'seed': seed,
           'test_mAP50': round(float(metrics.box.map50), 4),
           'test_mAP50_95': round(float(metrics.box.map), 4),
           'test_precision': round(float(metrics.box.mp), 4),
           'test_recall': round(float(metrics.box.mr), 4)}
    for i, c in enumerate(metrics.box.ap_class_index):
        row[f'ap50_{names[c]}'] = round(float(metrics.box.ap50[i]), 4)
    log_path = f'{results_dir}/run_log.csv'
    new = pd.DataFrame([row])
    if os.path.exists(log_path):
        old = pd.read_csv(log_path)
        old = old[old['run_name'] != run_name]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(log_path, index=False)
    return new


def run_experiment(run_name, model_name, data_yaml, epochs=50, seed=0, imgsz=640, batch=16,
                   patience=100, runs_dir=RUNS_DIR, results_dir=RESULTS_DIR):
    """Train one model, test it on the test split, save the run to Drive and log the results.
    model_name: 'yolov8n.pt' (pretrained) or 'yolov8n.yaml' (from scratch)."""
    from ultralytics import YOLO
    names = load_names(data_yaml)

    YOLO(model_name).train(data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch, seed=seed,
                           patience=patience, project=runs_dir, name=run_name, exist_ok=True)
    best = YOLO(f'{runs_dir}/{run_name}/weights/best.pt')
    m = best.val(data=data_yaml, split='test', project=runs_dir, name=f'{run_name}_test', exist_ok=True)

    save_runs_to_drive([run_name, f'{run_name}_test'], runs_dir, results_dir)
    log_run(run_name, model_name, m, names, epochs, seed, imgsz, batch, results_dir)
    print(f'\n{run_name}: test mAP50 = {m.box.map50:.3f}, mAP50-95 = {m.box.map:.3f}')
    return m


def make_neu_subset(local_data, fraction, seed=42, ext='.jpg'):
    """Copy a class-balanced fraction of the TRAIN images into a new folder and write a
    data.yaml for it. Val and test stay exactly the same as in the full dataset.
    The same seed is used every time, so the 10% set sits inside the 25% set."""
    names = load_names(f'{local_data}/data.yaml')
    out = f'{local_data}_{round(fraction * 100)}pct'
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(f'{out}/images/train')
    os.makedirs(f'{out}/labels/train')

    by_class = {}                                # group train images by the class of their first label
    for lbl in sorted(glob.glob(f'{local_data}/labels/train/*.txt')):
        lines = [l for l in open(lbl) if l.strip()]
        if lines:
            by_class.setdefault(int(lines[0].split()[0]), []).append(os.path.basename(lbl)[:-4])

    rng = random.Random(seed)
    n_img = 0
    for c, stems in sorted(by_class.items()):
        rng.shuffle(stems)
        for stem in stems[:max(1, round(len(stems) * fraction))]:
            shutil.copy2(f'{local_data}/images/train/{stem}{ext}', f'{out}/images/train/{stem}{ext}')
            shutil.copy2(f'{local_data}/labels/train/{stem}.txt', f'{out}/labels/train/{stem}.txt')
            n_img += 1

    cfg = {'path': out, 'train': 'images/train',
           'val': f'{local_data}/images/val', 'test': f'{local_data}/images/test',
           'nc': len(names), 'names': names}
    yaml.safe_dump(cfg, open(f'{out}/data.yaml', 'w'))
    print(f'{round(fraction * 100)}%: {n_img} training images -> {out}/data.yaml')
    return f'{out}/data.yaml'


# ----------------------------------------------------------------------------------------
# 4. MVTec AD tile
#    Image naming inside the YOLO tile dataset:  <defect>_<id>.png, good_train_<id>.png,
#    good_test_<id>.png.  Label 0 = good, 1 = defective (decided from the file name).
# ----------------------------------------------------------------------------------------
def mask_to_boxes(mask_path, dilate=15, min_area=30):
    """Turn a ground-truth mask into YOLO boxes (xc, yc, w, h as fractions of the image).
    Nearby pieces are joined first (dilate), specks smaller than min_area pixels are ignored."""
    m = (cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 0).astype('uint8')
    H, W = m.shape
    joined = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
    n, labels, _, _ = cv2.connectedComponentsWithStats(joined)
    boxes = []
    for i in range(1, n):
        ys, xs = np.where((labels == i) & (m > 0))
        if len(xs) < min_area:
            continue
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        boxes.append(((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
    return boxes


def list_defective_items(tile_root=TILE_ROOT):
    """Every defective test image with its mask: list of (defect_type, image_path, mask_path)."""
    items = []
    for t in sorted(os.listdir(f'{tile_root}/test')):
        if t == 'good':
            continue
        for f in sorted(os.listdir(f'{tile_root}/test/{t}')):
            items.append((t, f'{tile_root}/test/{t}/{f}', f'{tile_root}/ground_truth/{t}/{f[:-4]}_mask.png'))
    return items


def build_tile_split(out_dir, seed=42, tile_root=TILE_ROOT, results_dir=RESULTS_DIR,
                     n_good_train=50, n_good_val=10):
    """Build the YOLO dataset for tile and save the split as results/tile_split_seed<seed>.csv.

    - Defective images: split per defect type, about 60% train / 20% val / 20% test.
    - Good images from train/good: n_good_train go to train and n_good_val to val (as background,
      with empty label files).
    - All good images from test/good go to the test set.
    The same seed always gives the same split (seed 42 is the one used for the main results)."""
    items = list_defective_items(tile_root)
    shutil.rmtree(out_dir, ignore_errors=True)
    for s in ['train', 'val', 'test']:
        os.makedirs(f'{out_dir}/images/{s}')
        os.makedirs(f'{out_dir}/labels/{s}')
    rows = []                                        # (relative path, type, split) for the csv

    def add(split, src_img, name, boxes, kind, rel):
        shutil.copy(src_img, f'{out_dir}/images/{split}/{name}')
        with open(f'{out_dir}/labels/{split}/{name[:-4]}.txt', 'w') as f:
            for xc, yc, w, h in boxes:
                f.write(f'0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n')      # empty file for good images
        rows.append((rel, kind, split))

    rng = random.Random(seed)
    for t in sorted({i[0] for i in items}):
        group = [i for i in items if i[0] == t]
        rng.shuffle(group)
        n = round(0.2 * len(group))
        for k, (_, img_p, msk_p) in enumerate(group):
            split = 'test' if k < n else 'val' if k < 2 * n else 'train'
            add(split, img_p, f'{t}_{os.path.basename(img_p)}', mask_to_boxes(msk_p), t,
                f'test/{t}/{os.path.basename(img_p)}')

    good = sorted(os.listdir(f'{tile_root}/train/good'))
    rng.shuffle(good)
    for k, f in enumerate(good[:n_good_train + n_good_val]):
        add('train' if k < n_good_train else 'val', f'{tile_root}/train/good/{f}',
            f'good_train_{f}', [], 'good_train', f'train/good/{f}')
    for f in sorted(os.listdir(f'{tile_root}/test/good')):
        add('test', f'{tile_root}/test/good/{f}', f'good_test_{f}', [], 'good_test', f'test/good/{f}')

    with open(f'{out_dir}/data.yaml', 'w') as f:
        f.write(f'path: {out_dir}\ntrain: images/train\nval: images/val\ntest: images/test\n'
                f'names:\n  0: defect\n')
    os.makedirs(results_dir, exist_ok=True)
    csv_path = f'{results_dir}/tile_split_seed{seed}.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['path', 'type', 'split'])
        w.writerows(rows)

    from collections import Counter
    print(Counter((r[2], 'good' if r[1].startswith('good') else 'defective') for r in rows))
    print('saved:', csv_path)
    return out_dir


def score_test_images(model, test_dir, imgsz=640, conf=0.001):
    """Image-level anomaly score for every test image: the highest detection confidence,
    or 0 if nothing is detected. Returns a table with columns image, label, yolo_score."""
    imgs = list_images(test_dir)
    scores, labels = [], []
    for f in imgs:
        r = model.predict(f'{test_dir}/{f}', conf=conf, imgsz=imgsz, verbose=False)[0]
        scores.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
        labels.append(0 if f.startswith('good_') else 1)
    return pd.DataFrame({'image': imgs, 'label': labels, 'yolo_score': scores})


def image_auroc(model, test_dir, imgsz=640):
    """Image-level AUROC of a YOLO model on a test folder (see score_test_images)."""
    d = score_test_images(model, test_dir, imgsz)
    return roc_auc_score(d['label'], d['yolo_score'])


def make_tile_subset(data_dir, frac, seed=42,
                     defect_types=TILE_DEFECT_TYPES):
    """Keep a fraction of the defective TRAIN images (per defect type) plus all good train images.
    Same seed every call, so a smaller subset sits inside a bigger one.
    Returns (data.yaml path, number of defective images kept, total train images)."""
    out = f'{data_dir}_{int(frac * 100)}pct'
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(f'{out}/images/train')
    os.makedirs(f'{out}/labels/train')
    train_imgs = sorted(os.listdir(f'{data_dir}/images/train'))
    rng = random.Random(seed)
    keep, n_def = [], 0
    for t in defect_types:
        group = [f for f in train_imgs if f.startswith(t + '_')]
        rng.shuffle(group)
        k = group[:max(1, round(frac * len(group)))]
        keep += k
        n_def += len(k)
    keep += [f for f in train_imgs if f.startswith('good_')]
    for f in keep:
        shutil.copy(f'{data_dir}/images/train/{f}', f'{out}/images/train/{f}')
        shutil.copy(f'{data_dir}/labels/train/{f[:-4]}.txt', f'{out}/labels/train/{f[:-4]}.txt')
    with open(f'{out}/data.yaml', 'w') as f:
        f.write(f'path: {out}\ntrain: images/train\nval: {data_dir}/images/val\n'
                f'test: {data_dir}/images/test\nnames:\n  0: defect\n')
    return f'{out}/data.yaml', n_def, len(keep)


def run_tile_limited(frac, data_dir, seed=0, tag='', patience=100, runs_dir=RUNS_DIR,
                     results_dir=RESULTS_DIR, steps=1400):
    """Train on a fraction of the defective training images, test, and log to
    results/tile_limited_labels.csv. The number of epochs is scaled so every run gets about
    `steps` training steps. Use tag='_nostop', patience=1000 to switch early stopping off."""
    from ultralytics import YOLO
    yaml_path, n_def, n_total = make_tile_subset(data_dir, frac)
    epochs = round(steps / math.ceil(n_total / 16))
    name = f'tile_{int(frac * 100)}pct_seed{seed}{tag}'
    YOLO('yolov8n.pt').train(data=yaml_path, epochs=epochs, imgsz=640, batch=16, seed=seed,
                             project=runs_dir, name=name, exist_ok=True, plots=False,
                             verbose=False, patience=patience)
    best = YOLO(f'{runs_dir}/{name}/weights/best.pt')
    auroc = image_auroc(best, f'{data_dir}/images/test')
    m = best.val(data=yaml_path, split='test', verbose=False, plots=False)
    row = dict(run=name, defective_train_images=n_def, epochs=epochs, seed=seed, patience=patience,
               image_auroc=round(float(auroc), 3),
               test_mAP50=round(float(m.box.map50), 3),
               test_mAP50_95=round(float(m.box.map), 3))
    log = f'{results_dir}/tile_limited_labels.csv'
    old = pd.read_csv(log) if os.path.exists(log) else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(log, index=False)
    shutil.copytree(f'{runs_dir}/{name}', f'{results_dir}/{name}', dirs_exist_ok=True)
    print(row)
    return row


def run_tile_split(split_seed, train_seed=0, tile_root=TILE_ROOT, runs_dir=RUNS_DIR,
                   results_dir=RESULTS_DIR, epochs=200):
    """Build the tile split for `split_seed`, train YOLOv8n on it (early stopping off), score the
    test images and save results/tile_yolo_scores_split<seed>.csv. Returns one result row."""
    from ultralytics import YOLO
    out = build_tile_split(f'/content/tile_yolo_split{split_seed}', split_seed, tile_root, results_dir)
    name = f'tile_split{split_seed}_yolov8n'
    YOLO('yolov8n.pt').train(data=f'{out}/data.yaml', epochs=epochs, imgsz=640, batch=16,
                             seed=train_seed, project=runs_dir, name=name, exist_ok=True,
                             plots=False, verbose=False, patience=1000)
    best = YOLO(f'{runs_dir}/{name}/weights/best.pt')
    scores = score_test_images(best, f'{out}/images/test')
    scores.to_csv(f'{results_dir}/tile_yolo_scores_split{split_seed}.csv', index=False)
    m = best.val(data=f'{out}/data.yaml', split='test', verbose=False, plots=False)
    shutil.copytree(f'{runs_dir}/{name}', f'{results_dir}/{name}', dirs_exist_ok=True)
    row = dict(split_seed=split_seed, test_defective=int(scores['label'].sum()),
               test_images=len(scores),
               image_auroc=round(float(roc_auc_score(scores['label'], scores['yolo_score'])), 3),
               test_mAP50=round(float(m.box.map50), 3),
               test_mAP50_95=round(float(m.box.map), 3))
    print(row)
    return row


def time_inference(model, image_paths, imgsz=640, reps=3, warmup=10):
    """Mean time per image in ms (preprocess, inference, postprocess, total) as reported by YOLO."""
    for p in image_paths[:warmup]:                   # warm-up, not timed
        model.predict(p, imgsz=imgsz, verbose=False)
    pre, inf, post = [], [], []
    for _ in range(reps):
        for p in image_paths:
            sp = model.predict(p, imgsz=imgsz, verbose=False)[0].speed
            pre.append(sp['preprocess'])
            inf.append(sp['inference'])
            post.append(sp['postprocess'])
    out = dict(preprocess=np.mean(pre), inference=np.mean(inf), inference_std=np.std(inf),
               postprocess=np.mean(post))
    out['total'] = out['preprocess'] + out['inference'] + out['postprocess']
    return out

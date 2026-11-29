"""
Compare YOLO and PatchCore on the MVTec tile test images (image-level AUROC).

Inputs (all in RESULTS):
  tile_split_seed<S>.csv            columns: path, type, split          (from the YOLO notebook)
  tile_yolo_scores_seed0.csv        split 42 (Step 7)                   columns: image, label, yolo_score
  tile_yolo_scores_split<S>.csv     other splits (Step 11)              columns: image, label, yolo_score
  tile_patchcore_scores.csv         from the PatchCore side, optional   columns: path, patchcore_score
                                    one row for EVERY tile test image (84 defective + 33 good),
                                    path like  test/crack/000.png , higher score = more anomalous.
Outputs: tile_comparison.csv and tile_roc_split<S>.png in RESULTS.
Run it again whenever a new scores file appears.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else '/content/drive/MyDrive/SEA700/Project/results'
SPLIT_SEEDS = [42, 43, 44]


def yolo_name_to_path(name):
    """'crack_000.png' -> 'test/crack/000.png';  'good_test_000.png' -> 'test/good/000.png'."""
    if name.startswith('good_test_'):
        return 'test/good/' + name[len('good_test_'):]
    defect, num = name.rsplit('_', 1)
    return f'test/{defect}/{num}'


def load_yolo(seed):
    fn = 'tile_yolo_scores_seed0.csv' if seed == 42 else f'tile_yolo_scores_split{seed}.csv'
    p = f'{RESULTS}/{fn}'
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    d['path'] = d['image'].map(yolo_name_to_path)
    return d.set_index('path')['yolo_score']


pc_path = f'{RESULTS}/tile_patchcore_scores.csv'
pc = pd.read_csv(pc_path).set_index('path')['patchcore_score'] if os.path.exists(pc_path) else None
print('PatchCore scores:', 'found' if pc is not None else 'NOT found yet (YOLO only)')

rows = []
for seed in SPLIT_SEEDS:
    sp = f'{RESULTS}/tile_split_seed{seed}.csv'
    if not os.path.exists(sp):
        continue
    split = pd.read_csv(sp)
    test = split[split['split'] == 'test'].copy()
    test['label'] = (test['type'] != 'good_test').astype(int)
    test = test.set_index('path')
    row = {'split_seed': seed, 'test_images': len(test), 'test_defective': int(test['label'].sum())}
    plt.figure(figsize=(4.6, 4.2), dpi=200)
    for name, scores in [('YOLO', load_yolo(seed)), ('PatchCore', pc)]:
        if scores is None:
            continue
        missing = test.index.difference(scores.index)
        if len(missing):
            print(f'  split {seed}: {name} has no score for {len(missing)} test images, skipped')
            continue
        y, s = test['label'].values, scores.loc[test.index].values
        row[f'{name}_AUROC'] = round(float(roc_auc_score(y, s)), 3)
        fpr, tpr, _ = roc_curve(y, s)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUROC {row[f'{name}_AUROC']:.3f})")
    plt.plot([0, 1], [0, 1], color='#bdbdbd', lw=1, ls='--')
    plt.xlabel('False positive rate'); plt.ylabel('True positive rate')
    plt.title(f'Tile, split {seed}'); plt.legend(frameon=False, loc='lower right')
    plt.tight_layout(); plt.savefig(f'{RESULTS}/tile_roc_split{seed}.png'); plt.close()
    rows.append(row)

df = pd.DataFrame(rows)
print(df.to_string(index=False))
for col in [c for c in df.columns if c.endswith('_AUROC')]:
    print(f'{col}: mean {df[col].mean():.3f} +/- {df[col].std():.3f}  over {df[col].notna().sum()} split(s)')
df.to_csv(f'{RESULTS}/tile_comparison.csv', index=False)

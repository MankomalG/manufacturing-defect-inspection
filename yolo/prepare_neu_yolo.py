"""
Prepare NEU-DET (Kaggle version) for YOLO.

What it does
1. Reads train/ and validation/ (each with images/ and annotations/).
2. Splits the validation set 50/50 into val and test, balanced per class,
   using a fixed seed so everyone on the team gets the same split.
3. Converts Pascal VOC XML boxes to YOLO txt labels.
4. Writes a new folder in YOLO layout plus data.yaml. Originals are not changed.

Usage
    python prepare_neu_yolo.py --src "C:/path/to/archive/NEU-DET" --out "C:/path/to/neu_yolo"
"""
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_pairs(split_dir: Path):
    """Return list of (image_path, xml_path) for one split. Works even if images
    are inside class subfolders."""
    images = [p for p in (split_dir / "images").rglob("*") if p.suffix.lower() in IMG_EXTS]
    xmls = {p.stem: p for p in (split_dir / "annotations").rglob("*.xml")}
    pairs, missing = [], []
    for img in sorted(images):
        xml = xmls.get(img.stem)
        if xml is None:
            missing.append(img.name)
        else:
            pairs.append((img, xml))
    if missing:
        print(f"  WARNING: {len(missing)} images in {split_dir.name} have no XML (skipped), e.g. {missing[:3]}")
    return pairs


def parse_xml(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = float(size.find("width").text) if size is not None else 200.0
    h = float(size.find("height").text) if size is not None else 200.0
    objs = []
    for o in root.findall("object"):
        name = o.find("name").text.strip()
        bb = o.find("bndbox")
        xmin, ymin = float(bb.find("xmin").text), float(bb.find("ymin").text)
        xmax, ymax = float(bb.find("xmax").text), float(bb.find("ymax").text)
        objs.append((name, xmin, ymin, xmax, ymax))
    return w, h, objs


def to_yolo_lines(w, h, objs, class_to_id):
    lines = []
    for name, xmin, ymin, xmax, ymax in objs:
        xmin, xmax = max(0.0, xmin), min(w, xmax)
        ymin, ymax = max(0.0, ymin), min(h, ymax)
        if xmax <= xmin or ymax <= ymin:
            continue
        xc, yc = (xmin + xmax) / 2 / w, (ymin + ymax) / 2 / h
        bw, bh = (xmax - xmin) / w, (ymax - ymin) / h
        lines.append(f"{class_to_id[name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def write_split(pairs, split_name, out_root, class_to_id):
    img_out = out_root / "images" / split_name
    lbl_out = out_root / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    n_boxes = 0
    for img, xml in pairs:
        w, h, objs = parse_xml(xml)
        lines = to_yolo_lines(w, h, objs, class_to_id)
        n_boxes += len(lines)
        shutil.copy2(img, img_out / img.name)
        (lbl_out / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"  {split_name}: {len(pairs)} images, {n_boxes} boxes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="NEU-DET folder containing train/ and validation/")
    ap.add_argument("--out", required=True, help="output folder for the YOLO dataset")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Output folder {out} is not empty. Choose a new folder.")

    print("Reading files...")
    train_pairs = find_pairs(src / "train")
    val_pairs = find_pairs(src / "validation")

    # Class list from all XMLs, sorted so ids are stable.
    names = set()
    for _, xml in train_pairs + val_pairs:
        names.update(n for n, *_ in parse_xml(xml)[2])
    classes = sorted(names)
    class_to_id = {c: i for i, c in enumerate(classes)}
    print(f"Classes ({len(classes)}): {classes}")

    # Split validation 50/50 per class (class = first object in the image).
    by_class = defaultdict(list)
    for img, xml in val_pairs:
        objs = parse_xml(xml)[2]
        by_class[objs[0][0] if objs else "_none"].append((img, xml))
    rng = random.Random(args.seed)
    val_final, test_final = [], []
    for cls, items in sorted(by_class.items()):
        rng.shuffle(items)
        half = len(items) // 2
        test_final += items[:half]
        val_final += items[half:]

    print("Writing dataset...")
    write_split(train_pairs, "train", out, class_to_id)
    write_split(val_final, "val", out, class_to_id)
    write_split(test_final, "test", out, class_to_id)

    yaml = [f"path: {out.resolve().as_posix()}", "train: images/train", "val: images/val",
            "test: images/test", f"nc: {len(classes)}", "names:"]
    yaml += [f"  {i}: {c}" for i, c in enumerate(classes)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")

    # Record the split so the team can reproduce / verify it.
    (out / "split_seed.txt").write_text(f"seed={args.seed}\n")
    print(f"Done. Use this in YOLO: data={out / 'data.yaml'}")


if __name__ == "__main__":
    main()

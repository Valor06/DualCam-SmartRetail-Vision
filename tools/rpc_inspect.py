"""Summarize RPC (Retail Product Checkout) COCO-style annotations.

Usage: python tools/rpc_inspect.py <RPC_root>
"""
import json
import os
import sys
from collections import Counter


def short(v):
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) < 160 else s[:160] + "..."


def main(root):
    for split in ["train2019", "val2019", "test2019"]:
        img_dir = os.path.join(root, split)
        files = os.listdir(img_dir)
        exts = Counter(os.path.splitext(f)[1].lower() for f in files)
        with open(os.path.join(root, f"instances_{split}.json"), encoding="utf-8") as f:
            d = json.load(f)
        print(f"===== {split} =====")
        print(f"image files on disk: {len(files)} {dict(exts)}")
        print(f"top-level keys: {list(d.keys())}")
        for k, v in d.items():
            if isinstance(v, list):
                print(f"  {k}: list[{len(v)}]")
                if v:
                    print(f"    sample: {short(v[0])}")
            else:
                print(f"  {k}: {short(v)}")
        imgs, anns = d["images"], d.get("annotations", [])
        on_disk = set(files)
        missing = sum(1 for im in imgs if im["file_name"] not in on_disk)
        print(f"  images in json: {len(imgs)}, missing on disk: {missing}")
        sizes = Counter((im["width"], im["height"]) for im in imgs)
        print(f"  image sizes (top3): {sizes.most_common(3)}")
        if anns:
            per_img = Counter(a["image_id"] for a in anns)
            n = [per_img.get(im["id"], 0) for im in imgs]
            print(f"  anns: {len(anns)}, per image min/mean/max: {min(n)}/{sum(n)/len(n):.2f}/{max(n)}")
            print(f"  categories used: {len(set(a['category_id'] for a in anns))}")
        for extra in ["level", "difficulty"]:
            if imgs and extra in imgs[0]:
                print(f"  image['{extra}'] distribution: {dict(Counter(im[extra] for im in imgs))}")
        if split == "train2019" and "categories" in d:
            sup = Counter(c.get("supercategory") for c in d["categories"])
            print(f"  supercategories ({len(sup)}): {dict(sup)}")


if __name__ == "__main__":
    main(sys.argv[1])

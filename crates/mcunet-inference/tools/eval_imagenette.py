#!/usr/bin/env python3
"""Paired top-1/top-5 check on a balanced subset of the Imagenette validation split."""
import argparse
from io import BytesIO
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from export import interpreted_graph

# Imagenette class order -> index in the standard 1000-class ImageNet head.
IMAGENETTE = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('validation_parquet', type=Path)
    p.add_argument('--per-class', type=int, default=20)
    args = p.parse_args()
    table = pq.read_table(args.validation_parquet, columns=['label', 'image'])
    labels = table['label'].to_numpy()
    rng = np.random.default_rng(1098)
    selected = [(i, label) for label in range(10)
                for i in rng.choice(np.flatnonzero(labels == label), args.per_class, replace=False)]
    images = []
    for i, label in selected:
        jpeg = table['image'][int(i)].as_py()['bytes']
        with Image.open(BytesIO(jpeg)) as image:
            images.append((image.convert('RGB'), IMAGENETTE[label]))
    for side in (160, 64, 48, 32):
        _, _, model = interpreted_graph(args.model, side)
        top1 = top5 = 0
        for image, label in images:
            # Same center field of view at every side (224/256 crop convention).
            view = ImageOps.fit(image, (side, side), Image.Resampling.BILINEAR, bleed=1/16)
            pixels = np.asarray(view, dtype=np.uint8).view('i1') ^ np.int8(-128)
            model.set_tensor(model.get_input_details()[0]['index'], pixels[None, ...])
            model.invoke()
            scores = model.get_tensor(model.get_output_details()[0]['index'])[0]
            ranking = np.argsort(-scores.astype(np.int16), kind='stable')[:5]
            top1 += ranking[0] == label
            top5 += label in ranking
        print(f'{side}x{side}: top1={top1}/{len(images)} ({top1/len(images):.1%}); '
              f'top5={top5}/{len(images)} ({top5/len(images):.1%})', flush=True)


if __name__ == '__main__':
    main()

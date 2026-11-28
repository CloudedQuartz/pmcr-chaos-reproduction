"""Render fixed-slice error overlays from a verified trained-CRR ablation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


PANELS = (
    ('shared_crr', 'Shared CRR start'),
    ('primary', 'CRR + primary only'),
    ('foreground_ce', 'CRR + foreground CE'),
    ('adaptive_distance', 'CRR + centroid distance'),
)
COLORS = ((59, 173, 112), (247, 158, 38), (173, 107, 219))


def counts(pred, truth):
    return [int(mask.sum()) for mask in (pred & truth, ~pred & truth, pred & ~truth)]


def plot_rows(arrays, info, scores, indices):
    size, gap, row_height = 230, 12, 290
    width = 6 * (size + gap) + gap
    canvas = Image.new('RGB', (width, 95 + len(indices) * row_height), '#fafafa')
    draw = ImageDraw.Draw(canvas)
    title_font, body = ImageFont.load_default(size=21), ImageFont.load_default(size=15)
    draw.text((gap, 10), 'Matched CHAOS development slices | same query and support per row',
              font=title_font, fill='#131820')
    for col, label in enumerate(('True positive', 'Missed foreground', 'False positive')):
        x = gap + col * 207
        draw.rectangle((x, 42, x + 14, 55), fill=COLORS[col])
        draw.text((x + 20, 40), label, font=body, fill='#131820')
    organ = {1: 'Liver', 3: 'Left kidney', 4: 'Spleen'}
    for row_idx, i in enumerate(indices):
        image, truth = arrays['query'][i], arrays['target'][i]
        identifier = info[i]
        lo, hi = np.percentile(image, [1, 99])
        gray = np.zeros_like(image, dtype=np.uint8) if hi == lo else np.uint8(255 * np.clip((image-lo)/(hi-lo), 0, 1))
        rgb = np.repeat(gray[..., None], 3, axis=2)
        y = 76 + row_idx * row_height
        text = f"Episode {identifier['index']} | {organ[identifier['class_id']]} | patient {identifier['query_patient']}"
        draw.text((gap, y), text, font=body, fill='#131820')
        mask_image = Image.fromarray(np.uint8(truth) * 255)
        outline = truth & ~(np.asarray(mask_image.filter(ImageFilter.MinFilter(3))) > 0)
        annotated = rgb.copy()
        annotated[outline] = (97, 198, 252)
        panels = [('Query MRI', rgb, ''), ('Ground truth', annotated, '')]
        for key, title in PANELS:
            pred = arrays[key][i]
            overlay = rgb.copy()
            for pixels, color in zip((truth & pred, truth & ~pred, ~truth & pred), COLORS, strict=True):
                overlay[pixels] = 0.38 * rgb[pixels] + 0.62 * np.array(color)
            score = scores[key][i]
            metrics = f"Dice {score['slice_dice']:.3f} | FN {score['fn']} | FP {score['fp']}"
            panels.append((title, overlay, metrics))
        for col, (title, pixels, metrics) in enumerate(panels):
            x = gap + col * (size + gap)
            draw.text((x, y + 19), title, font=body, fill='#131820')
            canvas.paste(Image.fromarray(pixels).resize((size, size), Image.Resampling.NEAREST), (x, y + 37))
            draw.text((x, y + 270), metrics, font=body, fill='#131820')
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('record', type=Path)
    parser.add_argument('--figure', required=True, type=Path)
    parser.add_argument('--appendix', required=True, type=Path)
    args = parser.parse_args()
    record = json.loads(args.record.read_text())
    if record['status'] != 'completed' or record['held_out']:
        raise ValueError('only a completed development comparison can be rendered')
    meta = record['prediction_archive']
    archive = args.record.with_name(meta['name'])
    if hashlib.sha256(archive.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError('prediction archive hash mismatch')
    info = record['development']
    scores = {'shared_crr': record['before'], **{key: arm['after'] for key, arm in record['arms'].items()}}
    with np.load(archive, allow_pickle=False) as arrays:
        if arrays['episode'].tolist() != [row['index'] for row in info]:
            raise ValueError('prediction archive episode order mismatch')
        truth = arrays['target']
        if truth.dtype != np.bool_ or arrays['query'].shape != truth.shape or not np.isfinite(arrays['query']).all():
            raise ValueError('invalid aligned query image and target arrays')
        for key, _ in PANELS:
            pred = arrays[key]
            if pred.shape != truth.shape or pred.dtype != np.bool_:
                raise ValueError(f'invalid prediction array: {key}')
            for i, row in enumerate(scores[key]):
                if row['episode'] != info[i]['index'] or counts(pred[i], truth[i]) != [row[k] for k in ('tp', 'fn', 'fp')]:
                    raise ValueError(f'prediction counts disagree with scores: {key} episode {i}')
        chosen = [next(i for i, row in enumerate(info) if row['class_id'] == cls) for cls in (1, 3, 4)]
        with args.figure.open('xb') as file:
            plot_rows(arrays, info, scores, chosen).save(file, format='PNG')
        pages = [plot_rows(arrays, info, scores, range(offset, min(offset + 4, len(info))))
                 for offset in range(0, len(info), 4)]
        with args.appendix.open('xb') as file:
            pages[0].save(file, format='PDF', save_all=True, append_images=pages[1:], resolution=120)


if __name__ == '__main__':
    main()

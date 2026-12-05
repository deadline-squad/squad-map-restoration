"""Finished map tiles against the finer textures the game ships for some layers: the numbers of the thesis.

    MAPSR_TILES=<maptiles> MAPSR_MAPS=maps.json MAPSR_TEXTURES=<textures> MAPSR_PAIRS=<out> \
    python scripts/evaluate_render.py <pairs.json> <tile folder suffix> <out.json>

For every pair of `pairs.json` (see mapsr.data) the tiles `<slug><suffix>` and the bicubic whole-map texture are compared with the layer's
own texture inside its play area. The tiles are fitted to the whole-map texture only, so these textures are unseen (except the roof colour,
taken from Mutaha Seed v1, see tools/maprender in the deployment repo). A pair whose whole-map texture does not correlate with the layer's
own texture (MINIMUM_CORRELATION) is another scene, not a measurement, and is reported without metrics.
Metrics: LPIPS (VGG) on CROPS random crops of CROP_PX, SSIM, PSNR, edge F1 at 1, 2, 3 px, fine detail relative to the truth, CIEDE2000 of
16 m cells. The tiles are shifted by whole pixels onto the truth first: the shift goes into the report.
"""

import json
import os
import sys

import lpips
import numpy as np
import torch
from scipy import ndimage

from mapsr import config, data
from mapsr.metrics import colour_difference, detail, edge_f1, psnr, ssim

CROPS = 150
CROP_PX = 256
SEED = 7
SEARCH_M = 30.0
MINIMUM_CORRELATION = 0.2
CELL_M = 16.0


def best_shift(truth, image, search):
    """(dy, dx) of the highest correlation of the edges of `image` with those of `truth`, at most `search` px."""
    a, b = data.edges(truth), data.edges(image)
    a, b = a - a.mean(), b - b.mean()
    product = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), a.shape)
    rows, columns = a.shape
    near = np.zeros(a.shape, bool)
    near[np.ix_(np.r_[0 : search + 1, rows - search : rows], np.r_[0 : search + 1, columns - search : columns])] = True
    product[~near] = -np.inf
    row, column = np.unravel_index(np.argmax(product), a.shape)
    return int(row - rows if row > rows // 2 else row), int(column - columns if column > columns // 2 else column)


def lpips_of(net, device, image, truth, centres):
    """Mean LPIPS and per-crop values over crops around `centres`."""
    half = CROP_PX // 2
    values = []
    for y, x in centres:
        a = (
            torch.from_numpy(image[y - half : y + half, x - half : x + half].astype(np.float32) / 127.5 - 1)
            .permute(2, 0, 1)[None]
            .to(device)
        )
        b = (
            torch.from_numpy(truth[y - half : y + half, x - half : x + half].astype(np.float32) / 127.5 - 1)
            .permute(2, 0, 1)[None]
            .to(device)
        )
        with torch.no_grad():
            values.append(net(a, b).item())
    return np.array(values)


def metrics_of(image, truth, mask, region, cell_px, net, device, centres):
    """All metrics of one picture on the bounding box `region` of the mask, and the per-crop LPIPS."""
    y0, y1, x0, x1 = region
    box, reference, inside = image[y0:y1, x0:x1].astype(np.float32), truth[y0:y1, x0:x1].astype(np.float32), mask[y0:y1, x0:x1]
    perceptual = lpips_of(net, device, image, truth, centres)
    return {
        "lpips": round(float(perceptual.mean()), 4),
        "ssim": round(ssim(box, reference, inside), 4),
        "psnr": round(psnr(box, reference, inside), 2),
        "edge_f1": [round(edge_f1(box, reference, inside, tolerance=t)[0], 3) for t in (1, 2, 3)],
        "detail_ratio": round(detail(box, inside) / detail(reference, inside), 2),
        "ciede2000": round(colour_difference(box, reference, inside, cell_px), 2),
    }, perceptual


def main():
    specs_path, suffix, out_path = sys.argv[1:4]
    with open(specs_path) as handle:
        specs = json.load(handle)
    maps = config.load_maps()
    maps.update({slug + suffix: maps[slug] for slug in {spec["slug"] for spec in specs}})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    results = []
    for spec in specs:
        pair_spec = dict(spec, slug=spec["slug"] + suffix, tag=spec["tag"] + suffix)
        summary = data.build_pair(**pair_spec)
        result = {
            "pair": spec["tag"],
            "layer": spec["layer"],
            "step_m": summary["step_m"],
            "whole_map_correlation": summary["registration_corr"],
            "whole_map_shift_px": summary["shift_base_px"],
        }
        results.append(result)
        if summary["registration_corr"] < MINIMUM_CORRELATION:
            result["excluded"] = "the whole-map texture and the layer's own texture show different scenes"
            continue
        pair = np.load(os.path.join(config.PAIRS, f"{pair_spec['tag']}.npz"))
        truth, base, tiles, mask = pair["truth"], pair["base"], pair["guide"], pair["mask"]
        step = summary["step_m"]
        dy, dx = best_shift(truth, tiles, int(round(SEARCH_M / step)))
        tiles = np.roll(tiles, (dy, dx), (0, 1))
        result["tiles_shift_m"] = [round(dx * step, 2), round(dy * step, 2)]
        rows, columns = np.where(mask)
        region = (rows.min(), rows.max() + 1, columns.min(), columns.max() + 1)
        inside = ndimage.uniform_filter(mask.astype(np.float32), CROP_PX) > 0.98
        inside[:CROP_PX, :] = inside[-CROP_PX:, :] = inside[:, :CROP_PX] = inside[:, -CROP_PX:] = False
        ys, xs = np.where(inside)
        picks = np.random.default_rng(SEED).choice(len(ys), CROPS, replace=len(ys) < CROPS)
        centres = list(zip(ys[picks], xs[picks], strict=True))
        cell_px = max(int(round(CELL_M / step)), 1)
        result["current"], current_values = metrics_of(base, truth, mask, region, cell_px, net, device, centres)
        result["new"], new_values = metrics_of(tiles, truth, mask, region, cell_px, net, device, centres)
        result["crops_better_lpips"] = f"{int((new_values < current_values).sum())}/{CROPS}"
        print(json.dumps(result), flush=True)
    with open(out_path, "w") as handle:
        json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()

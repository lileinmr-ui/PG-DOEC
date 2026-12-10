from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from pgdoec import PGDOEC, reconstruct, rss
ROOT = Path(__file__).resolve().parent
EXAMPLE = ROOT / "example"
def cancel(observed, coefficients):
    taps = coefficients.shape[1]
    pad = taps // 2
    other = np.pad(observed[::-1], ((0, 0), (0, 0), (0, 0), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(other, taps, axis=-1)
    return observed - np.sum(windows * coefficients[:, None, None, None, :], axis=-1)
def icer(observed, mr, whitening):
    def transformed_rss(pair):
        mixed = (whitening @ pair.reshape(2, -1)).reshape(pair.shape)
        return rss(reconstruct(mixed))

    calibration = transformed_rss(mr)
    gain = np.vdot(calibration, rss(reconstruct(mr))) / np.vdot(calibration, calibration)
    return gain * transformed_rss(observed)
def meeno(observed, projector):
    width = projector.shape[0] // 2
    windows = np.lib.stride_tricks.sliding_window_view(observed, width, axis=-1)
    hankel = np.moveaxis(windows, 0, -2)
    filtered = (hankel.reshape(-1, 2 * width) @ projector).reshape(hankel.shape)
    folded = np.zeros_like(observed)
    counts = np.zeros(observed.shape[-1])
    for offset in range(width):
        span = slice(offset, offset + windows.shape[-2])
        folded[..., span] += np.moveaxis(filtered[..., offset], -1, 0)
        counts[span] += 1
    return folded / counts

def compare(observed, mr):
    model = PGDOEC.from_pretrained(EXAMPLE / "model.npz", device="cpu")
    corrected = model.calibrate(mr).predict(observed)
    with np.load(EXAMPLE / "baselines.npz", allow_pickle=False) as fit:
        images = {
            "Input": rss(reconstruct(observed))[0],
            "Scalar": rss(reconstruct(cancel(observed, fit["scalar"])))[0],
            "FIR": rss(reconstruct(cancel(observed, fit["fir"])))[0],
            "ICER": icer(observed, mr, fit["whitening"])[0],
            "MEENO": rss(reconstruct(meeno(observed, fit["projector"])))[0],
            "PG-DOEC": rss(reconstruct(corrected))[0],
        }
    return corrected, images

def save_figure(reference, images, errors, path):
    size, gap, top = 256, 12, 140
    second = top + size + 62
    canvas = Image.new("RGB", (7 * (size + gap) + gap, second + size + gap), "white")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.load_default(size=32)
    note = ImageFont.load_default(size=25)
    ink, accent = "#192F42", "#00746C"
    draw.text((gap, 36), "Water phantom, slice 3", font=heading, fill=ink, anchor="lm")
    draw.text(
        (canvas.width - gap, 36),
        "Narrowband EMI   /   0 dB volume SNR",
        font=heading,
        fill=ink,
        anchor="rm",
    )
    draw.line((gap, 72, canvas.width - gap, 72), fill="#B8CDD4", width=2)
    peak = reference.max()
    stops = np.array(
        [[6, 9, 28], [62, 30, 100], [140, 41, 117], [209, 66, 83], [248, 141, 65], [255, 241, 157]]
    )
    palette = np.column_stack(
        [np.interp(np.linspace(0, 5, 256), range(6), band) for band in stops.T]
    ).astype(np.uint8)
    for j, (name, image) in enumerate({"Reference": reference, **images}.items()):
        left = gap + j * (size + gap)
        center = left + size // 2
        color = accent if name == "PG-DOEC" else ink
        draw.text((center, top - 34), name, font=heading, fill=color, anchor="mm", stroke_width=1)
        gray = np.rint(np.clip(image / peak, 0, 1) * 255).astype(np.uint8)
        canvas.paste(
            Image.fromarray(gray).resize((size, size), Image.Resampling.NEAREST), (left, top)
        )
        label = f"{errors[name]:.3f}" if j else "NRMSE"
        draw.text((center, second - 32), label, font=heading, fill=color, anchor="mm")
        if j:
            error = np.abs(image - reference) / peak
            indices = np.rint(np.clip(error / 0.5, 0, 1) * 255).astype(np.uint8)
            panel = Image.fromarray(palette[indices]).resize((size, size), Image.Resampling.NEAREST)
            canvas.paste(panel, (left, second))
    middle = gap + size // 2
    draw.text((middle, second + 57), "Absolute error", font=heading, fill=ink, anchor="mm")
    draw.text((middle, second + 98), "% of reference peak", font=note, fill=ink, anchor="mm")
    canvas.paste(Image.fromarray(np.tile(palette, (21, 1, 1))), (gap, second + 139))
    for x, label, anchor in [(gap, "0", "lm"), (middle, "25", "mm"), (gap + size, "50+", "rm")]:
        draw.text((x, second + 186), label, font=note, fill=ink, anchor=anchor)
    canvas.save(path)
def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with np.load(EXAMPLE / "phantom.npz", allow_pickle=False) as data:
        corrected, images = compare(data["observed"], data["mr_calibration"])
        reference = rss(reconstruct(data["reference"]))[0]

    norm = np.linalg.norm(reference)
    errors = {name: np.linalg.norm(image - reference) / norm for name, image in images.items()}
    for name, value in errors.items():
        print(f"{name:>8}   NRMSE {value:.6f}")
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    np.savez_compressed(results / "reconstruction.npz", kspace=corrected, rss=images["PG-DOEC"])
    save_figure(reference, images, errors, results / "phantom.png")

if __name__ == "__main__":
    main()

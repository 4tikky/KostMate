"""Generate transparent, RGB, resize and EXIF cases alongside two repo illustrations."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def make_fixtures(folder):
    folder.mkdir(parents=True, exist_ok=False)
    assets = Path(__file__).resolve().parents[1] / "frontend/public/images"
    for name in ("kitchen.webp", "collections.webp"):
        shutil.copyfile(assets / name, folder / name)
    chart = Image.new("RGB", (640, 640))
    draw = ImageDraw.Draw(chart)
    for i, color in enumerate(("#ff0000", "#00ff00", "#0000ff", "#ffffff")):
        x, y = 320 * (i % 2), 320 * (i // 2)
        draw.rectangle((x, y, x + 319, y + 319), fill=color)
    chart.save(folder / "rgb-square.png")

    y, x = np.indices((517, 777))
    rgb = Image.fromarray(np.stack(((x * 13 + y * 7) % 256, (x + y * 11) % 256, (x * 5 + y) % 256), -1)
                          .astype("uint8"))
    rgb.save(folder / "odd-gradient.png")
    exif = rgb.getexif()
    exif[274] = 6
    rgb.save(folder / "exif-6.jpg", exif=exif, quality=95)

    rgba = Image.new("RGBA", (641, 427), (255, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    draw.rectangle((21, 34, 319, 406), fill=(0, 255, 0, 128))
    draw.rectangle((320, 50, 630, 415), fill=(0, 0, 255, 255))
    rgba.save(folder / "alpha.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    make_fixtures(parser.parse_args().output)

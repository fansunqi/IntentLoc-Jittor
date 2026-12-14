"""Build a small parquet fixture in the Embodied-R1 / RoboRefIt schema.

The real training split is 15 GB; this writes a handful of rows with the same
columns so the REG dataset, the polygon patch labels and the Gaussian target can
be exercised (and compared between the two implementations) without it.

    python tools/parity/make_reg_fixture.py --out /tmp/parity/reg_fixture
"""

import argparse
import io
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

INSTRUCTION_PREFIX = (
    "Provide one or more points coordinate of objects region this sentence describes:"
)
SUFFIX = " The results are presented in a format similar to [(x1, y1), (x2, y2)]."

# (size, referring expression, polygon in original-image pixels)
SAMPLES = [
    ((640, 480), "the red cup on the left", [[60, 120], [180, 120], [180, 260], [60, 260]]),
    ((800, 600), "the blue box behind the bottle",
     [[320, 80], [700, 80], [700, 220], [500, 220], [500, 520], [320, 520]]),   # concave
    ((512, 384), "the small switch", [[301, 207], [309, 207], [309, 215], [301, 215]]),  # tiny
    ((1024, 768), "the keyboard", [[100, 500], [900, 500], [900, 700], [100, 700]]),
    ((480, 640), "the green marker", [[200, 100], [260, 90], [300, 300], [210, 320]]),   # rotated
]


def render(size, polygon, seed):
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    ImageDraw.Draw(image).polygon([(float(x), float(y)) for x, y in polygon], fill=(220, 30, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for i, (size, expression, polygon) in enumerate(SAMPLES):
        rows.append({
            "id": f"fixture-{i}",
            "problem": f"<image>\n{INSTRUCTION_PREFIX} {expression}{SUFFIX}",
            "answer": "<type>point_rec</type>" + json.dumps({"segmentation": polygon}),
            "images": [{"bytes": render(size, polygon, seed=i), "path": None}],
            "data_type": "point_rec",
        })
    # A two-corner row: the loader must expand it into a rectangle, not drop it.
    corner_polygon = [[40, 50], [160, 170]]
    rows.append({
        "id": "fixture-corners",
        "problem": f"<image>\n{INSTRUCTION_PREFIX} the mug{SUFFIX}",
        "answer": "<type>point_rec</type>" + json.dumps({"segmentation": corner_polygon}),
        "images": [{"bytes": render((640, 480), [[40, 50], [160, 50], [160, 170], [40, 170]], seed=99),
                    "path": None}],
        "data_type": "point_rec",
    })

    schema = pa.schema([
        ("id", pa.string()),
        ("problem", pa.string()),
        ("answer", pa.string()),
        ("images", pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))),
        ("data_type", pa.string()),
    ])
    path = os.path.join(args.out, "train.parquet")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    with open(os.path.join(args.out, "data.yaml"), "w") as f:
        f.write(f"datasets:\n  - parquet_path: {os.path.abspath(path)}\n")
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()

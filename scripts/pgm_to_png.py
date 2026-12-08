"""Wandelt ein PGM (8 oder 16 Bit) in ein 8-Bit-PNG zum Ansehen um.

Aufruf:
    python scripts/pgm_to_png.py eingabe.pgm ausgabe.png [--no-stretch]

Standard: Der kleinste Wert im Bild wird schwarz, der größte weiß (Kontrast gestreckt).
So sind auch Bilder mit kleinem Wertebereich gut zu erkennen, z. B. ein Wärmebild,
dessen Werte nur zwischen 13.000 und 58.000 liegen.
Mit --no-stretch wird stattdessen 0 .. maxval auf 0 .. 255 abgebildet.

Windows öffnet PGM-Dateien nicht ohne Weiteres; die PNGs sind außerdem für das README.
Benötigt numpy und Pillow (beides in Anaconda enthalten).
"""

import argparse

import numpy as np
from PIL import Image


def read_pgm(path: str) -> tuple[np.ndarray, int]:
    """Liest ein binäres PGM (P5). Rückgabe: (Pixel als 2D-Array, maxval)."""
    with open(path, "rb") as f:
        data = f.read()

    # Header: 4 Einträge (P5, Breite, Höhe, maxval), getrennt durch Whitespace.
    # Kommentare beginnen mit '#' und gehen bis zum Zeilenende.
    tokens = []
    pos = 0
    while len(tokens) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while data[pos:pos + 1] not in (b"\n", b""):
                pos += 1
            continue
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    pos += 1   # genau ein Whitespace nach maxval, danach beginnen die Rohdaten

    if tokens[0] != b"P5":
        raise ValueError(f"{path}: kein binäres PGM (P5), sondern {tokens[0]!r}")
    width, height, maxval = (int(t) for t in tokens[1:])

    # Bei maxval > 255 belegt jeder Wert 2 Bytes, big-endian.
    dtype = ">u2" if maxval > 255 else "u1"
    pixels = np.frombuffer(data, dtype=dtype, count=width * height, offset=pos)
    return pixels.reshape(height, width), maxval


def main() -> None:
    parser = argparse.ArgumentParser(description="PGM (8/16 Bit) -> 8-Bit-PNG")
    parser.add_argument("input", help="Eingabedatei (.pgm)")
    parser.add_argument("output", help="Ausgabedatei (.png)")
    parser.add_argument("--no-stretch", action="store_true",
                        help="0 .. maxval statt Minimum .. Maximum auf 0 .. 255 abbilden")
    args = parser.parse_args()

    pixels, maxval = read_pgm(args.input)
    values = pixels.astype(np.float64)

    if args.no_stretch:
        lo, hi = 0, maxval
    else:
        lo, hi = int(pixels.min()), int(pixels.max())

    if hi > lo:
        scaled = (values - lo) * 255.0 / (hi - lo)
    else:
        scaled = np.zeros_like(values)   # konstantes Bild: alles schwarz

    out = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
    Image.fromarray(out).save(args.output)

    height, width = pixels.shape
    print(f"{args.output}: {width} x {height}, Werte {lo} .. {hi} -> 0 .. 255")


if __name__ == "__main__":
    main()

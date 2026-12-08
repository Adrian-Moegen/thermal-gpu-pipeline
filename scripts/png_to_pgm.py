"""Wandelt ein Bild (PNG, TIFF, ...) in ein 16-Bit-PGM für thermal_pipeline um.

Aufruf:
    python scripts/png_to_pgm.py eingabe.png ausgabe.pgm

Umrechnung je nach Bildtyp:
    16 Bit Graustufen (z. B. 16-Bit-PNG/TIFF)  -> Werte unverändert übernehmen
    8 Bit Graustufen                           -> Wert * 257 (255 wird zu 65535)
    Farbe (RGB, RGBA, Palette)                 -> erst in Graustufen, dann * 257

Ausgabe: PGM P5, maxval 65535, 2 Bytes pro Wert, höherwertiges Byte zuerst (big-endian).
Benötigt numpy und Pillow (beides in Anaconda enthalten).
"""

import argparse
import sys

import numpy as np
from PIL import Image

# Pillow-Modi für 16-Bit-Graustufen ("I" = 32-Bit-Ganzzahl, so öffnet Pillow
# 16-Bit-PNGs je nach Version).
MODES_16BIT = {"I;16", "I;16B", "I;16L", "I"}


def to_uint16(img: Image.Image) -> np.ndarray:
    """Bild als 2D-Array uint16 (Höhe x Breite)."""
    if img.mode in MODES_16BIT:
        values = np.asarray(img).astype(np.int64)
        return np.clip(values, 0, 65535).astype(np.uint16)
    if img.mode == "F":
        sys.exit("Fehler: Gleitkommabilder (Modus F) werden nicht unterstützt; "
                 "die Skalierung auf 16 Bit wäre willkürlich.")
    if img.mode != "L":
        img = img.convert("L")          # Farbe -> Graustufen
    return np.asarray(img).astype(np.uint16) * 257


def write_pgm16(path: str, pixels: np.ndarray) -> None:
    height, width = pixels.shape
    header = f"P5\n{width} {height}\n65535\n".encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        f.write(pixels.astype(">u2").tobytes())   # >u2 = uint16 big-endian


def main() -> None:
    parser = argparse.ArgumentParser(description="Bild -> 16-Bit-PGM (P5, big-endian)")
    parser.add_argument("input", help="Eingabebild, z. B. PNG oder TIFF")
    parser.add_argument("output", help="Ausgabedatei (.pgm)")
    args = parser.parse_args()

    with Image.open(args.input) as img:
        mode = img.mode
        pixels = to_uint16(img)

    write_pgm16(args.output, pixels)
    height, width = pixels.shape
    print(f"{args.output}: {width} x {height}, Modus {mode}, "
          f"Werte {pixels.min()} .. {pixels.max()}")


if __name__ == "__main__":
    main()

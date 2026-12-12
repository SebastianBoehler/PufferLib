"""Convert P5 PGM frames to nearest-neighbour upscaled PNGs (stdlib only)."""
import struct, sys, zlib
from pathlib import Path

def pgm2png(src: Path, dst: Path, k: int = 4) -> None:
    data = src.read_bytes()
    parts = data.split(maxsplit=4)
    w, h = int(parts[1]), int(parts[2])
    px = parts[4][: w * h]
    rows = []
    for y in range(h):
        row = bytes(b for b in px[y * w:(y + 1) * w] for _ in range(k))
        rows.extend([b"\x00" + row] * k)
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w * k, h * k, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b"")
    dst.write_bytes(png)

if __name__ == "__main__":
    d = Path(sys.argv[1])
    for f in sorted(d.glob("*.pgm")):
        pgm2png(f, f.with_suffix(".png"))
        print(f.with_suffix(".png"))

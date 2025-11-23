import argparse
from pathlib import Path
import math
import numpy as np
from PIL import Image
import asciigen  # expects asciigen.py in same folder


def compute_edge_fraction(gray):
    """Return normalized mean edge magnitude (0..1) using Sobel kernels."""
    a = np.asarray(gray, dtype=np.float32) / 255.0
    if a.shape[0] < 3 or a.shape[1] < 3:
        return 0.0
    gx = (
        - a[:-2, :-2] - 2*a[1:-1, :-2] - a[2:, :-2]
        + a[:-2, 2:] + 2*a[1:-1, 2:] + a[2:, 2:]
    )
    gy = (
        a[:-2, :-2] + 2*a[:-2,1:-1] + a[:-2,2:]
        - a[2:, :-2] - 2*a[2:,1:-1] - a[2:,2:]
    )
    mag = np.hypot(gx, gy)
    if mag.size == 0:
        return 0.0
    n = mag / (mag.max() + 1e-9)
    return float(n.mean())


def pick_tile_size(base_tile, edge_frac, img_diag_px, min_tile=4, max_tile=48):
    """
    Compute tile size:
    - More edges -> smaller tile (higher resolution).
    - Larger image diagonal -> allow slightly larger tiles to keep glyph count reasonable.
    """
    # edge influence: scale between 0.6..1.4 depending on density
    edge_scale = 1.0 - (edge_frac * 0.8)  # when edge_frac high, reduce tile
    # image size influence: large images can use larger tiles for performance
    diag = img_diag_px
    img_scale = 1.0
    if diag > 4000:
        img_scale = 1.4
    elif diag > 2500:
        img_scale = 1.2
    elif diag < 1500:
        img_scale = 0.85

    tile = int(round(base_tile * edge_scale * img_scale))
    tile = max(min_tile, min(max_tile, tile))
    return tile


def main():
    p = argparse.ArgumentParser(description='Scale ASCII symbols by image edges -> render single ASCII image')
    p.add_argument('--input', '-i', required=True)
    p.add_argument('--output', '-o', required=True)
    p.add_argument('--base-tile', type=int, default=12, help='Base tile size (px)')
    p.add_argument('--thumb', type=int, default=12, help='Thumb size for matching')
    p.add_argument('--font', type=str, default=None, help='TTF font path (optional)')
    p.add_argument('--use-cuda', action='store_true', help='Use CuPy if available')
    p.add_argument('--max-dim', type=int, default=4000, help='Max image dimension (min enforced 2048)')
    args = p.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    if not in_path.exists():
        raise SystemExit(f'Input not found: {in_path}')

    # load and clamp size
    img = Image.open(str(in_path)).convert('RGBA')
    user_max = max(2048, int(args.max_dim))
    if max(img.size) > user_max:
        scale = user_max / max(img.size)
        new_size = (int(img.width*scale), int(img.height*scale))
        img = img.resize(new_size, resample=Image.LANCZOS)

    # compute edge fraction
    gray = img.convert('L')
    edge_frac = compute_edge_fraction(gray)
    diag = math.hypot(img.width, img.height)

    tile = pick_tile_size(args.base_tile, edge_frac, diag)
    print(f'[INFO] edge_frac={edge_frac:.3f} diag={int(diag)} -> chosen tile={tile}px')

    # Build atlas and converter
    glyphs = None  # use default in asciigen.GlyphAtlas (current default in file)
    atlas = asciigen.GlyphAtlas(glyphs=glyphs, thumb_size=(args.thumb, args.thumb), font_path=args.font, font_scale=1.0)
    atlas.build(use_gpu=args.use_cuda)

    conv = asciigen.AsciiConverter(atlas, tile_size=tile, thumb_size=(args.thumb, args.thumb), use_gpu=args.use_cuda)
    glyph_grid, gw, gh = conv.image_to_grid(img)
    final = conv.render_glyph_grid(glyph_grid, gw, gh)

    final.save(str(out_path))
    print(f'[INFO] Saved ASCII image to {out_path}')


if __name__ == '__main__':
    main()

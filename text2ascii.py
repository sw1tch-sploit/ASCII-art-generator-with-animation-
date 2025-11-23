#!/usr/bin/env python3
"""
Simple text -> ASCII-art generator.

Usage:
  python text2ascii.py --text "Hello World" --width 80
  echo "Hello" | python text2ascii.py --width 60
  python text2ascii.py --text "Hi" --out art.txt

Attempts to use pyfiglet for good ASCII fonts if available,
otherwise renders text to an image and maps brightness -> chars.
"""
import sys
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def try_pyfiglet_render(text, width):
    try:
        import pyfiglet
    except Exception:
        return None
    fig = pyfiglet.Figlet()
    # simple wrap if needed
    lines = fig.renderText(text).splitlines()
    # if width requested, clip/pad
    if width:
        out = []
        for L in lines:
            if len(L) <= width:
                out.append(L)
            else:
                # naive chunk
                for i in range(0, len(L), width):
                    out.append(L[i:i+width])
        return "\n".join(out)
    return "\n".join(lines)

def ensure_font(font_path=None, size=120):
    if font_path:
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except Exception:
            pass
    # try common fonts
    for name in ("DejaVuSansMono.ttf", "DejaVuSans.ttf", "arial.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except Exception:
            continue
    return ImageFont.load_default()

def image_render_text_to_ascii(text, width=80, font_path=None, font_size=180, chars="@%#*+=-:. " , invert=False):
    # Render text to large image
    font = ensure_font(font_path, size=font_size)
    # estimate size
    dummy = Image.new("L", (10,10), 0)
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0,0), text, font=font)
    w, h = bbox[2]-bbox[0], bbox[3]-bbox[1]
    canvas_w = max(1, w + 20)
    canvas_h = max(1, h + 20)
    img = Image.new("L", (canvas_w, canvas_h), color=255)  # white bg
    draw = ImageDraw.Draw(img)
    draw.text((10,10), text, font=font, fill=0)  # black text

    # Downsample to target width preserving aspect ratio with correction for character height
    aspect_correction = 0.55  # characters are taller than wide
    scale = width / float(img.width)
    new_w = width
    new_h = max(1, int(img.height * scale * aspect_correction))
    img_small = img.resize((new_w, new_h), resample=Image.LANCZOS)

    arr = np.array(img_small, dtype=np.float32)  # 0..255 (0=black)
    # normalize to 0..1 with black=1 (so darker -> earlier chars)
    norm = 1.0 - (arr / 255.0)
    if invert:
        norm = 1.0 - norm
    # map to chars
    n_chars = len(chars)
    indices = (norm * (n_chars - 1)).astype(np.int32)
    lines = []
    for row in indices:
        line = "".join(chars[i] for i in row)
        lines.append(line)
    return "\n".join(lines)

def render_text_to_image(text, font_path=None, font_size=180, padding=20, bg=255, fg=0):
    """Render plain text to a PIL RGBA image and return it.
    Keeps it simple: white background (bg), black text (fg) by default.
    """
    font = ensure_font(font_path, size=font_size)
    # measure text
    dummy = Image.new("L", (10, 10), bg)
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    canvas_w = max(1, w + padding * 2)
    canvas_h = max(1, h + padding * 2)
    img = Image.new("RGBA", (canvas_w, canvas_h), (bg, bg, bg, 255))
    draw = ImageDraw.Draw(img)
    draw.text((padding, padding), text, font=font, fill=(fg, fg, fg, 255))
    return img

def main():
    p = argparse.ArgumentParser(description="Text -> ASCII art")
    p.add_argument("--text", "-t", type=str, default=None, help="Text to convert (if omitted, reads stdin)")
    p.add_argument("--width", "-w", type=int, default=80, help="Output width in characters")
    p.add_argument("--font", type=str, default=None, help="Optional TTF font path")
    p.add_argument("--font-size", type=int, default=180, help="Font size used for raster render fallback")
    p.add_argument("--chars", type=str, default="@%#*+=-:. ", help="Characters from dark->light")
    p.add_argument("--invert", action="store_true", help="Invert brightness mapping")
    p.add_argument("--out", "-o", type=str, default=None, help="Save ASCII art to file instead of stdout")
    args = p.parse_args()

    if args.text is None:
        data = sys.stdin.read()
        text = data.strip()
        if not text:
            print("No text provided (use --text or pipe text).", file=sys.stderr)
            sys.exit(2)
    else:
        text = args.text

    # try pyfiglet first for nice fonts
    art = try_pyfiglet_render(text, args.width)
    if art is None:
        art = image_render_text_to_ascii(text, width=args.width, font_path=args.font, font_size=args.font_size, chars=args.chars, invert=args.invert)

    if args.out:
        Path(args.out).write_text(art, encoding="utf-8")
    else:
        print(art)

if __name__ == "__main__":
    main()

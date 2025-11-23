# ASCII Animator Suite

Small toolkit to convert images and text to high-fidelity ASCII animations and stills.
Includes:
- `asciigen.py` — main engine: image → glyph grid → animated frames → MP4/GIF
- `scale_symbols.py` — helper to pick tile size from image edge density and render a still ASCII image
- `text2ascii.py` — text → ASCII-art renderer (also provides a helper to render text as an image used by asciigen)

Quick goals: preserve hard edges, map depth to glyphs (dark -> light: @, #, *, =, -, .), keep animations smooth and stable.

## Requirements

Recommended Python 3.9+.

Core Python packages:
- numpy
- Pillow
- imageio[ffmpeg]
- tqdm

Optional but recommended for better edge detection and performance:
- opencv-python (cv2) — better edge detection (Canny)
- scikit-image — fallback/filters
- pyfiglet — nicer ASCII fonts for text2ascii
- cupy-cudaXX (optional) — CuPy for GPU acceleration (install matching your CUDA)
- windows-curses (Windows only) — enables curses-based TUI

Install via pip (example):
````bash
pip install numpy Pillow imageio[ffmpeg] tqdm
pip install opencv-python scikit-image pyfiglet
# Optional GPU (install appropriate wheel for your CUDA)
# pip install cupy-cuda12x
# On Windows TUI:
# pip install windows-curses
````

System-level:
- ffmpeg (required by imageio for MP4/GIF writing). Ensure `ffmpeg` is in your PATH.

## Files & Usage

Basic ASCII from an image (CLI):
````bash
python asciigen.py --input in.png --output out.mp4 --tile 12 --method codex --frames 90
````

Render text to animation (text rendered to image first):
````bash
python asciigen.py --text "Hello World" --output out.mp4 --method codex --tile 12
````

Quick still ASCII image with adaptive tile sizing:
````bash
python scale_symbols.py --input in.png --output ascii.png --base-tile 12
````

Standalone text to ASCII art:
````bash
python text2ascii.py --text "Hello" --width 80 --out art.txt
# or via stdin:
echo "Hello" | python text2ascii.py --width 80
````

TUI:
````bash
python asciigen.py --tui
````

Flags of interest:
- `--thumb` — thumbnail size used for glyph matching (default 12)
- `--symbols` — provide custom glyph string (overrides defaults)
- `--use-cuda` — attempt to use CuPy GPU acceleration
- `--use-dx12` — placeholder (requires a Python DX12 binding; optional)
- `--font` — path to a TTF font for rendering glyphs/text
- `--max-dim` — clamp input image max dimension (default 4000; min enforced 2048)

## How the engine works (short)
- Builds a GlyphAtlas of glyph thumbnails (pre-rendered).
- Converts the input image to a glyph grid by tile:
  - Computes robust edge map (cv2 Canny → skimage Sobel → PIL fallback), hard-thresholds and dilates edges.
  - Estimates global depth (luminance) thresholds and maps tiles to glyphs by depth (darkest -> `@`, then `#`, `*`, `=`, `-`, `.`).
  - If a tile contains a hard edge, it is forced to the densest glyph (preserving sharp lines).
  - Tile average color is stored and used when rendering glyphs, so output retains source color.
- Animator caches a base ASCII image and overlays animations non-destructively to avoid per-frame glyph re-selection jitter.

## Troubleshooting & Tips
- If edges look poor: install `opencv-python` for Canny. If not available, ensure `scikit-image` is installed so we can use Sobel.
- If animations glitch due to GPU paths: try without `--use-cuda` (CPU path is stable).
- If fonts render incorrectly on Windows, pass `--font "C:\Windows\Fonts\consola.ttf"` (or another TTF).
- For very large images, increase `--max-dim` carefully or reduce `--tile` to keep runtime reasonable.
- If `ffmpeg` missing, imageio write will fail — install ffmpeg from your package manager or https://ffmpeg.org/ and add to PATH.
- To debug glyph usage, use `--symbols` to supply limited glyph sets and inspect the produced atlas.

## Performance notes
- Building the glyph atlas is the most expensive step but reused per run. Consider reusing a precomputed, reduced atlas for repeated runs.
- GPU (CuPy) accelerates matching but needs a compatible CUDA/CuPy wheel.

## License & Contact
- This is example code — adapt as needed. No warranty. For issues, inspect console logs and ensure required packages are installed.


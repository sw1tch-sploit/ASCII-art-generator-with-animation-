#!/usr/bin/env python3

import os
import sys
import math
import argparse
import textwrap
import time
# Optional DX12 import removed here; use try_import_dx12() at runtime to probe for a DX12 binding.
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import imageio
from tqdm import tqdm
import random

import text2ascii

# Optional imports
try:
    from skimage.metrics import structural_similarity as ssim
    _has_ssim = True
except Exception:
    _has_ssim = False

# Lazy import cupy if requested at runtime
_cupy = None
_dx12 = None

# -------------------- Utilities --------------------

def try_import_cupy():
    global _cupy
    if _cupy is not None:
        return _cupy
    try:
        import cupy as cp
        _cupy = cp
        print('[INFO] CuPy available: using GPU acceleration')
    except Exception as e:
        _cupy = None
        print('[INFO] CuPy not available or failed to import:', e)
    return _cupy


def try_import_dx12():
    """Try to import a DX12 Python binding. This is a best-effort placeholder:
    most environments won't have a direct DX12 Python package. If present,
    return the module-like object; otherwise return None.
    """
    global _dx12
    if _dx12 is not None:
        return _dx12
    try:
        # placeholder names; replace with your DX12 Python binding if available
        import d3d12 as d3d12_mod  # type: ignore
        _dx12 = d3d12_mod
        print('[INFO] DX12 binding available: will attempt DX12-accelerated paths')
    except Exception:
        # Keep failure silent here; the caller (AsciiConverter) will warn if the user explicitly requested DX12.
        _dx12 = None
    return _dx12


def ensure_font(font_path=None, size=24):
    """Return a PIL ImageFont object. Try given path, then DejaVu, then default."""
    if font_path:
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except Exception as e:
            print('[WARN] Could not load font at', font_path, '->', e)
    # Try DejaVuSansMono, common on many systems
    try:
        return ImageFont.truetype('consola.ttf', size=size)
    except Exception:
        pass
    try:
        # use raw-string to avoid invalid escape-sequence warning on Windows path
        return ImageFont.truetype(r'C:\Windows\Fonts\consola.ttf', size=size)
    except Exception:
        pass
    # fallback
    print('[WARN] Falling back to default bitmap font; Unicode coverage may be limited')
    return ImageFont.load_default()


# -------------------- GlyphAtlas --------------------
class GlyphAtlas:
    """Pre-render a large glyph set into small grayscale thumbnails so matching
    is a vector comparison rather than rendering every candidate.

    Attributes:
        glyphs: list of glyph chars
        thumbs: numpy array (N, thumb_h, thumb_w) uint8
        vectors: numpy array (N, thumb_h*thumb_w) float32 normalized
    """

    def __init__(self, glyphs=None, thumb_size=(12,12), font_path=None, font_scale=1.0):
        self.thumb_w, self.thumb_h = thumb_size
        self.font_path = font_path
        self.font_scale = font_scale
        self.font = ensure_font(font_path, size=int(max(12, self.thumb_h*font_scale*2)))

        if glyphs is None:
            self.glyphs = self._build_default_glyphset()
        else:
            self.glyphs = list(glyphs)

        # limit glyph count to avoid extremely slow precomputation for crazy sets
        # but still allow thousands if user provides them
        self._max_glyphs = 5000
        if len(self.glyphs) > self._max_glyphs:
            print(f'[WARN] glyph set large ({len(self.glyphs)}); truncating to {self._max_glyphs}')
            self.glyphs = self.glyphs[:self._max_glyphs]

        self.thumbs = None
        self.vectors = None
        self.avg = None

    def _build_default_glyphset(self):
        # Minimal glyph set requested: - + = * # @
        # Keep as a list of single-character strings for downstream processing.
        return list("-+=*#@")

    def build(self, use_gpu=False):
        """Render each glyph to an offscreen PIL image and compute grayscale
        thumbnail vectors.
        """
        N = len(self.glyphs)
        thumbs = np.zeros((N, self.thumb_h, self.thumb_w), dtype=np.uint8)
        avg = np.zeros(N, dtype=np.float32)

        # We'll reuse a single image for rendering
        canvas = Image.new('L', (self.thumb_w, self.thumb_h), color=0)
        draw = ImageDraw.Draw(canvas)

        for i, g in enumerate(tqdm(self.glyphs, desc='Building glyph atlas')):
            # clear
            draw.rectangle([(0,0),(self.thumb_w, self.thumb_h)], fill=0)
            # render glyph centered
            # choose font size relative to thumb
            # We already selected a font scaled up in constructor; adjust position
            try:
                draw.text((self.thumb_w/2, self.thumb_h/2), g, font=self.font, anchor='mm', fill=255)
            except Exception:
                # some glyphs may not be renderable; skip
                draw.text((1,1), '?', font=self.font, fill=255)
            # downsample to ensure uniform thumb size
            thumb = canvas.resize((self.thumb_w, self.thumb_h), resample=Image.LANCZOS)
            arr = np.array(thumb, dtype=np.uint8)
            # invert? We want brighter pixels -> higher values; text rendered white on black works
            thumbs[i] = arr
            avg[i] = float(arr.mean())

        self.thumbs = thumbs
        self.avg = avg
        # flatten and normalize
        vectors = thumbs.reshape(N, -1).astype(np.float32)
        # normalize vectors to zero mean, unit variance to be robust
        vectors -= vectors.mean(axis=1, keepdims=True)
        std = vectors.std(axis=1, keepdims=True)
        std[std==0] = 1.0
        vectors /= std
        self.vectors = vectors

        print(f'[INFO] Built glyph atlas: {N} glyphs; thumb {self.thumb_w}x{self.thumb_h}')

    def find_best(self, patch_vector, use_ssim=False, top_k=1, gpu=None):
        """Given a flattened patch_vector (shape D,), return index of best glyph.
        If GPU (cupy) provided, uses it.
        """
        # patch_vector expected normalized similarly to self.vectors
        if patch_vector.ndim != 1:
            patch_vector = patch_vector.ravel()
        if gpu is not None:
            # use cupy dot product to compute squared distances fast
            cp = gpu
            v = cp.asarray(patch_vector)
            M = cp.asarray(self.vectors)  # (N, D)
            # compute pairwise squared Euclidean distances via ||a-b||^2 = ||a||^2 + ||b||^2 - 2a.b
            a2 = cp.sum(v*v)
            b2 = cp.sum(M*M, axis=1)
            dots = M.dot(v)
            d2 = a2 + b2 - 2*dots
            idx = int(cp.asnumpy(cp.argmin(d2)))
            return idx
        else:
            # numpy
            dots = self.vectors.dot(patch_vector)
            # pick max dot product (since vectors are normalized) -> minimal angle
            idx = int(np.argmax(dots))
            return idx

    def __len__(self):
        return len(self.glyphs)


# -------------------- AsciiConverter --------------------
class AsciiConverter:
    def __init__(self, atlas: GlyphAtlas, tile_size=12, thumb_size=(12,12), use_gpu=False, use_ssim=False, use_dx12=False):
        self.atlas = atlas
        self.tile_size = tile_size
        self.thumb_size = thumb_size
        self.use_gpu = use_gpu
        self.use_ssim = use_ssim and _has_ssim

        # DX12 support flag + runtime placeholder
        self.use_dx12 = use_dx12
        self._dx12 = None

        self._gpu = None
        if use_gpu:
            self._gpu = try_import_cupy()
            if self._gpu is None:
                print('[WARN] GPU (CuPy) requested but not available; continuing on CPU')
                self.use_gpu = False

        if use_dx12:
            self._dx12 = try_import_dx12()
            if self._dx12 is None:
                # silent fallback to CPU when DX12 binding not present
                self.use_dx12 = False

    def estimate_depth_levels(self, gray_image, levels=5):
        """Return luminance thresholds that split image into `levels` depth layers.
        gray_image: 2D array or PIL 'L' image (0..1 or 0..255). Returns sorted thresholds (levels-1 values).
        """
        arr = np.array(gray_image, dtype=np.float32)
        # accept 0..1 or 0..255
        if arr.max() <= 1.01:
            arr = (arr * 255.0).astype(np.float32)
        # compute percentile cut points (avoid extreme clamping)
        pcts = [100.0 * i / levels for i in range(1, levels)]
        thr = np.percentile(arr.ravel(), pcts).astype(np.float32)
        return thr

    # Replace AsciiConverter.image_to_grid body with stronger edge detection + bias
    def image_to_grid(self, image: Image.Image, grid_w=None, grid_h=None):
        """Convert PIL image to a grid of glyphs with colors.
        Returns: list of dicts per cell: {glyph, r,g,b, lum, edge}
        Uses depth-based mapping: darkest -> '@', then '#', '*', '=', '-'.

        If atlas doesn't contain these glyphs, falls back to density-picked glyphs.
        """
        img_rgb = image.convert('RGB')
        W, H = img_rgb.size
        # grayscale 0..1
        gray = np.array(image.convert('L'), dtype=np.float32) / 255.0

        # Improved edge detection (try cv2.Canny -> skimage.sobel -> PIL+Sobel fallback).
        edge_map = np.zeros_like(gray)
        try:
            import cv2
            g8 = (gray * 255.0).clip(0,255).astype(np.uint8)
            blur = cv2.GaussianBlur(g8, (5,5), 0)
            edges = cv2.Canny(blur, 50, 150)  # 0 or 255
            edge_map = (edges.astype(np.float32) / 255.0)
        except Exception:
            try:
                # skimage path
                from skimage.filters import sobel, gaussian
                gblur = gaussian(gray, sigma=1.0)
                ed = sobel(gblur)
                # normalize
                edge_map = (ed / (ed.max() + 1e-9)).astype(np.float32)
            except Exception:
                # PIL fallback: mild Gaussian blur then finite-difference Sobel
                from PIL import ImageFilter
                pil_g = Image.fromarray((gray*255.0).astype(np.uint8))
                pil_blur = pil_g.filter(ImageFilter.GaussianBlur(radius=1.0))
                gb = np.array(pil_blur, dtype=np.float32) / 255.0
                if gb.shape[0] < 3 or gb.shape[1] < 3:
                    edge_map = np.zeros_like(gb)
                else:
                    gx = (
                        - gb[:-2, :-2] - 2*gb[1:-1, :-2] - gb[2:, :-2]
                        + gb[:-2, 2:] + 2*gb[1:-1, 2:] + gb[2:, 2:]
                    )
                    gy = (
                        gb[:-2, :-2] + 2*gb[:-2,1:-1] + gb[:-2,2:]
                        - gb[2:, :-2] - 2*gb[2:,1:-1] - gb[2:,2:]
                    )
                    mag = np.hypot(gx, gy)
                    if mag.size == 0:
                        nmag = np.zeros_like(gb[1:-1,1:-1])
                    else:
                        nmag = mag / (mag.max() + 1e-9)
                    edge_map = np.zeros_like(gb)
                    edge_map[1:-1,1:-1] = nmag

        # convert any non-binary edge_map to a 0..1 float map then hard-threshold will follow
        edge_map = edge_map.astype(np.float32)

        # Hard binary edges: threshold at a high percentile to keep only strong edges
        # Use a slightly more conservative percentile to focus on prominent lines.
        th = np.percentile(edge_map, 90)
        bin_edges = (edge_map >= th).astype(np.uint8)

        # Dilate edges (3x3) and optionally expand to a 5x5 footprint for robustness
        dilated = bin_edges.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                rolled = np.roll(np.roll(bin_edges, dy, axis=0), dx, axis=1)
                if dy == -1:
                    rolled[-1, :] = 0
                elif dy == 1:
                    rolled[0, :] = 0
                if dx == -1:
                    rolled[:, -1] = 0
                elif dx == 1:
                    rolled[:, 0] = 0
                dilated |= rolled
        # second pass to thicken further
        dil2 = dilated.copy()
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                rolled = np.roll(np.roll(dilated, dy, axis=0), dx, axis=1)
                if dy < 0:
                    rolled[dy:, :] = 0
                elif dy > 0:
                    rolled[:dy, :] = 0
                if dx < 0:
                    rolled[:, dx:] = 0
                elif dx > 0:
                    rolled[:, :dx] = 0
                dil2 |= rolled
        dilated = dil2

        edge_map = dilated.astype(np.float32)  # binary edge mask 0/1 (hard)

        # Determine grid size
        if grid_w is None or grid_h is None:
            grid_w = max(1, W // self.tile_size)
            grid_h = max(1, H // self.tile_size)

        # Prepare densest glyph fallback (single best dense glyph)
        dense_idx = None
        if hasattr(self.atlas, 'avg') and len(self.atlas.avg) > 0:
            # densest glyph = max avg (bright in thumb = dense)
            dense_idx = int(np.argmax(self.atlas.avg))
        else:
            dense_idx = 0

        # Prepare depth mapping (darkest -> lightest). Include '.' as the lightest.
        preferred = ['@', '#', '*', '=', '-', '.']  # darkest -> lightest
        # check availability
        has_all_pref = all(p in self.atlas.glyphs for p in preferred)
        if has_all_pref:
            # mapping_glyphs index 0 darkest
            mapping_glyphs = preferred
        else:
            # fallback: pick top (levels) glyphs by avg density (descending)
            N = len(self.atlas.glyphs)
            if hasattr(self.atlas, 'avg') and self.atlas.avg is not None and len(self.atlas.avg) == N:
                order = np.argsort(-self.atlas.avg)  # densest first
                levels = min(len(preferred), N)
                mapping_glyphs = [self.atlas.glyphs[int(order[i])] for i in range(levels)]
                # if less than 5, pad with most-dense char
                while len(mapping_glyphs) < len(preferred):
                    mapping_glyphs.append(mapping_glyphs[-1])
            else:
                # last resort: use first glyph repeated
                mapping_glyphs = [self.atlas.glyphs[0]] * len(preferred)

        # compute global luminance thresholds (5 levels)
        thresholds = self.estimate_depth_levels(gray, levels=len(mapping_glyphs))

        glyph_grid = [None] * (grid_w * grid_h)

        # For each tile decide glyph, compute average edge presence
        for gy in range(grid_h):
            for gx in range(grid_w):
                sx = int(gx * W / grid_w)
                sy = int(gy * H / grid_h)
                ex = int((gx+1) * W / grid_w)
                ey = int((gy+1) * H / grid_h)
                # clamp
                sx = max(0, min(W-1, sx))
                sy = max(0, min(H-1, sy))
                ex = max(sx+1, min(W, ex))
                ey = max(sy+1, min(H, ey))

                region = img_rgb.crop((sx, sy, ex, ey)).convert('RGB')
                arr_rgb = np.array(region)
                avg_color = tuple(arr_rgb.mean(axis=(0,1)).astype(int).tolist())
                r, g, b = avg_color[:3]
                lum = int(0.2126*r + 0.7152*g + 0.0722*b)  # 0..255

                # tile edge coverage (fraction of pixels that are edges)
                tile_edge = 0.0
                if ey > sy and ex > sx:
                    tile_edge = float(edge_map[sy:ey, sx:ex].mean())

                # Thumbnail vector for atlas matching (still available if needed)
                thumb = region.resize(self.thumb_size, resample=Image.LANCZOS).convert('L')
                vec = np.array(thumb, dtype=np.float32).ravel()
                vec -= vec.mean()
                std = vec.std() if vec.std() != 0 else 1.0
                vec /= std

                # Primary match (kept for backup)
                idx = None
                if self.use_gpu and self._gpu is not None:
                    try:
                        idx = self.atlas.find_best(vec, gpu=self._gpu)
                    except Exception:
                        idx = None
                if idx is None:
                    idx = self.atlas.find_best(vec)

                # If tile includes a hard edge, force the densest glyph (prevents loss of edge)
                EDGE_TILE_THRESHOLD = 0.12  # tile fraction -> can tune
                if tile_edge >= EDGE_TILE_THRESHOLD and dense_idx is not None:
                    # use preferred densest glyph if available, else atlas densest
                    if has_all_pref:
                        glyph = '@'
                    else:
                        glyph = self.atlas.glyphs[dense_idx]
                else:
                    # map lum into level via thresholds
                    # thresholds is ascending (e.g. [thr1, thr2, thr3, thr4])
                    level = int(np.searchsorted(thresholds, lum))
                    level = max(0, min(len(mapping_glyphs)-1, level))
                    glyph = mapping_glyphs[level]

                # store edge strength for potential use in render/animation
                glyph_grid[gy*grid_w + gx] = {'glyph': glyph, 'r': avg_color[0], 'g': avg_color[1], 'b': avg_color[2], 'lum': lum, 'edge': tile_edge}
        return glyph_grid, grid_w, grid_h

    def render_glyph_grid(self, glyph_grid, grid_w, grid_h, out_size=None, font_path=None, font_scale=1.0, bg=(0,0,0)):
        """Render glyph grid to an RGB PIL image at given out_size. If out_size
        is None, compute from grid and tile_size.
        """
        if out_size is None:
            out_w = grid_w * self.tile_size
            out_h = grid_h * self.tile_size
        else:
            out_w, out_h = out_size
        img = Image.new('RGB', (out_w, out_h), color=bg)
        draw = ImageDraw.Draw(img)
        # compute font size to fit tile - use smaller glyphs (≈75% of tile) for a denser look
        effective_font_scale = font_scale * getattr(self.atlas, 'font_scale', 1.0)
        font_size = max(6, int(self.tile_size * 0.75 * effective_font_scale))
        font = ensure_font(font_path or self.atlas.font_path, size=font_size)
        draw.font = font
        for y in range(grid_h):
            for x in range(grid_w):
                c = glyph_grid[y*grid_w + x]
                if c is None: continue
                glyph = c['glyph']
                # draw glyphs using the tile's average color from the conversion step
                # fall back to white if color info missing
                color = (c.get('r', 255), c.get('g', 255), c.get('b', 255)) if isinstance(c, dict) else (255,255,255)
                px = x * self.tile_size
                py = y * self.tile_size
                # draw centered in the tile for better visual when glyphs are smaller
                try:
                    # Use anchor 'mm' for precise centering if supported by PIL version; fallback to offsets
                    try:
                        draw.text((px + self.tile_size*0.5, py + self.tile_size*0.5), glyph, font=font, anchor='mm', fill=color)
                    except Exception:
                        draw.text((px + self.tile_size*0.12, py + self.tile_size*0.06), glyph, font=font, fill=color)
                except Exception:
                    # fail-safe: draw a placeholder
                    draw.text((px, py), '?', font=font, fill=color)
        return img


# -------------------- Animator --------------------
class Animator:
    def __init__(self, converter: AsciiConverter):
        self.conv = converter
        # cached base ASCII image (RGB)
        self.base_image = None

    def set_base(self, glyph_grid, grid_w, grid_h):
        """Render and cache the static base ASCII image once (preserves hard edges)."""
        try:
            self.base_image = self.conv.render_glyph_grid(glyph_grid, grid_w, grid_h)
        except Exception:
            self.base_image = None

    def morph_frames(self, glyph_grid, grid_w, grid_h, frames=30):
        """Show the cached base image clearly, then produce a smooth, gentle
        brightening sequence so animation is stable and initial picture is visible.
        """
        out = []
        # ensure base is cached
        if self.base_image is None:
            self.set_base(glyph_grid, grid_w, grid_h)
        base = self.base_image
        if base is None:
            # fallback to rendering directly
            base = self.conv.render_glyph_grid(glyph_grid, grid_w, grid_h)

        # show the base image clearly for a few frames (initial picture)
        hold = max(1, min(3, frames // 10))
        for _ in range(hold):
            out.append(base.copy())

        # remaining frames: gentle brightening overlay (white glow) that increases smoothly
        remaining = max(0, frames - hold)
        for i in range(remaining):
            t = (i + 1) / float(max(1, remaining))
            # alpha for white overlay: small max (≈0.18) to avoid washing out details
            alpha = 0.02 + 0.16 * (0.5 - 0.5 * math.cos(t * math.pi))  # smooth ease-in/out
            layer = Image.new('RGBA', base.size, (255, 255, 255, int(255 * alpha)))
            composed = Image.alpha_composite(base.convert('RGBA'), layer).convert('RGB')
            out.append(composed)
        return out

    def wave_frames(self, glyph_grid, grid_w, grid_h, frames=60, amplitude=8, freq=3.0):
        """Overlay a translucent wave shimmer on cached base (non-destructive)."""
        out = []
        tile = self.conv.tile_size
        font = ensure_font(self.conv.atlas.font_path, size=max(6, int(tile * 0.75 * getattr(self.conv.atlas,'font_scale',1.0))))
        # ensure base exists
        if self.base_image is None:
            self.set_base(glyph_grid, grid_w, grid_h)
        base_rgb = self.base_image
        for tframe in range(frames):
            base = base_rgb.convert('RGBA')
            layer = Image.new('RGBA', base.size, (0,0,0,0))
            draw = ImageDraw.Draw(layer)
            phase = (tframe / frames) * 2 * math.pi
            for y in range(grid_h):
                for x in range(grid_w):
                    c = glyph_grid[y*grid_w + x]
                    if c is None: continue
                    glyph = c['glyph']
                    offset = int(math.sin((x/grid_w)*freq*2*math.pi + phase) * amplitude)
                    px = x*tile + tile*0.12
                    py = y*tile + tile*0.06 + offset
                    try:
                        draw.text((px, py), glyph, font=font, fill=(255,255,255,100))
                    except Exception:
                        pass
            composed = Image.alpha_composite(base, layer).convert('RGB')
            out.append(composed)
        return out

    def particle_frames(self, glyph_grid, grid_w, grid_h, frames=90):
        """Overlay moving particles while preserving base ASCII layout."""
        tile = self.conv.tile_size
        W = grid_w * tile; H = grid_h * tile
        # prepare particle pool (glyphs sampled from grid)
        particles = []
        for y in range(grid_h):
            for x in range(grid_w):
                c = glyph_grid[y*grid_w + x]
                if c is None: continue
                tx = x*tile; ty = y*tile
                side = np.random.choice(['top','bottom','left','right'])
                if side == 'top': sx = np.random.uniform(0,W); sy = -np.random.uniform(20,H)
                elif side == 'bottom': sx = np.random.uniform(0,W); sy = H + np.random.uniform(20,H)
                elif side == 'left': sx = -np.random.uniform(20,W); sy = np.random.uniform(0,H)
                else: sx = W + np.random.uniform(20,W); sy = np.random.uniform(0,H)
                particles.append({'glyph': c['glyph'], 'x':sx,'y':sy,'tx':tx,'ty':ty,'vx':0.0,'vy':0.0})
        out = []
        font = ensure_font(self.conv.atlas.font_path, size=max(6, int(tile * 0.75 * getattr(self.conv.atlas,'font_scale',1.0))))
        for f in range(frames):
            # use cached base for stability
            if self.base_image is None:
                self.set_base(glyph_grid, grid_w, grid_h)
            base = self.base_image.convert('RGBA')
            layer = Image.new('RGBA', base.size, (0,0,0,0))
            draw = ImageDraw.Draw(layer)
            done = True
            for p in particles:
                dx = p['tx'] - p['x']; dy = p['ty'] - p['y']
                p['vx'] += dx * 0.02; p['vy'] += dy * 0.02
                p['vx'] *= 0.85; p['vy'] *= 0.85
                p['x'] += p['vx']; p['y'] += p['vy']
                if abs(dx) > 0.5 or abs(dy) > 0.5:
                    done = False
                try:
                    draw.text((p['x'] + tile*0.12, p['y'] + tile*0.06), p['glyph'], font=font, fill=(255,255,255,140))
                except:
                    pass
            composed = Image.alpha_composite(base, layer).convert('RGB')
            out.append(composed)
            if done:
                for _ in range(6):
                    out.append(out[-1])
                break
        return out

    def glitch_frames(self, glyph_grid, grid_w, grid_h, frames=40, intensity=0.08):
        """Non-destructive glitch: overlay random flickers instead of replacing base glyphs."""
        out = []
        N = grid_w * grid_h
        tile = self.conv.tile_size
        font = ensure_font(self.conv.atlas.font_path, size=max(6, int(tile * 0.75 * getattr(self.conv.atlas,'font_scale',1.0))))
        for t in range(frames):
            base = self.conv.render_glyph_grid(glyph_grid, grid_w, grid_h)
            layer = Image.new('RGBA', base.size, (0,0,0,0))
            draw = ImageDraw.Draw(layer)
            k = int(N * intensity)
            indices = np.random.choice(N, size=k, replace=False)
            for idx in indices:
                y = idx // grid_w; x = idx % grid_w
                orig = glyph_grid[idx]
                if orig is None: continue
                # pick a random glyph from atlas to flash
                rand_glyph = np.random.choice(self.conv.atlas.glyphs)
                px = x * tile + tile*0.12; py = y * tile + tile*0.06
                try:
                    draw.text((px, py), rand_glyph, font=font, fill=(255,255,255,180))
                except:
                    pass
            composed = Image.alpha_composite(base.convert('RGBA'), layer).convert('RGB')
            out.append(composed)
        return out

    def flow_frames(self, glyph_grid, grid_w, grid_h, frames=90, max_dist=180, drift=3):
        """Overlay flowing translucent glyphs; keep base intact."""
        tile = self.conv.tile_size
        W = grid_w * tile; H = grid_h * tile
        particles = []
        for y in range(grid_h):
            for x in range(grid_w):
                c = glyph_grid[y*grid_w + x]
                if c is None: continue
                px = x * tile; py = y * tile
                particles.append({'glyph': c['glyph'], 'ox': px, 'oy': py, 'x': px, 'y': py})
        out = []
        font = ensure_font(self.conv.atlas.font_path, size=max(6, int(tile * 0.75 * getattr(self.conv.atlas,'font_scale',1.0))))
        for f in range(frames):
            if self.base_image is None:
                self.set_base(glyph_grid, grid_w, grid_h)
            base = self.base_image.convert('RGBA')
            layer = Image.new('RGBA', base.size, (0,0,0,0))
            draw = ImageDraw.Draw(layer)
            t = f / frames
            for p in particles:
                edge_factor = (p['ox'] / W)
                flow = edge_factor * max_dist * t
                vy = math.sin((p['oy'] * 0.12) + f * 0.15) * drift
                p['x'] = p['ox'] - flow
                p['y'] = p['oy'] + vy
                fade = max(0, 1 - flow / max_dist)
                intensity = int(255 * fade)
                col = (intensity, intensity, intensity, 140)
                if p['x'] > -40:
                    try:
                        draw.text((p['x'] + tile*0.12, p['y'] + tile*0.06), p['glyph'], font=font, fill=col)
                    except:
                        pass
            composed = Image.alpha_composite(base, layer).convert('RGB')
            out.append(composed)
        return out


class CodexShimmer:
    """
    CODEX-style shimmering ASCII animation engine.
    Produces multi-frame shimmer overlay using the glyph atlas and input glyph grid.
    """
    def __init__(self, converter, cycle_speed=6.0, chaos=0.35):
        self.conv = converter
        self.speed = float(cycle_speed)
        # chaos now controls occasional full random swaps; keep low for smoothness
        self.chaos = float(chaos) * 0.6
        # per-grid seeds will be lazily created in frames()
        self._seed_phase = None
        self._seed_jitter = None
        self._last_shape = (0, 0)

    # Replace CodexShimmer.frames with non-destructive shimmer overlay
    def frames(self, glyph_grid, gw, gh, frames=90):
        # Use cached base image from Animator if available to avoid re-render jitter
        tile = self.conv.tile_size
        out = []
        font = ensure_font(self.conv.atlas.font_path, size=max(6, int(tile * 0.75 * getattr(self.conv.atlas,'font_scale',1.0))))

        if self._seed_phase is None or self._last_shape != (gw, gh):
            self._seed_phase = np.random.rand(gh, gw) * 2.0 * math.pi
            self._seed_jitter = (np.random.rand(gh, gw) * 0.8)
            self._last_shape = (gw, gh)

        # try to use animator's cached base (if user called animator.set_base)
        base_image = None
        try:
            # animator is often available as conv in this context; check for attribute
            anim = getattr(self.conv, '_animator', None)
            if anim is not None and getattr(anim, 'base_image', None) is not None:
                base_image = anim.base_image
        except Exception:
            base_image = None
        # fallback: render once locally
        if base_image is None:
            base_image = self.conv.render_glyph_grid(glyph_grid, gw, gh)

        for f in range(frames):
            base = base_image.convert('RGBA')
            layer = Image.new('RGBA', base.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(layer)
            t = f / float(frames)
            for y in range(gh):
                for x in range(gw):
                    c = glyph_grid[y*gw + x]
                    if c is None: continue
                    glyph = c['glyph']
                    # per-cell phase for coherent shimmer
                    phase = self._seed_phase[y, x]
                    jitter = self._seed_jitter[y, x]
                    # shimmer amplitude from noise field (smooth)
                    noise = 0.5 * math.sin((x * 0.14 + y * 0.11) + t * 6.0 + phase) + 0.5 * math.cos((x * 0.07 - y * 0.09) + t * 3.6 + phase * 0.5)
                    # compute intensity (grayscale) for shimmer (0..255)
                    shimmer = int(80 + 175 * (0.5 + 0.5 * noise))
                    # small positional jitter
                    dx = math.sin(t * 0.6 + phase) * jitter * (tile * 0.06)
                    dy = math.cos(t * 0.45 + phase * 0.8) * jitter * (tile * 0.04)
                    px = x * tile + dx + tile*0.12
                    py = y * tile + dy + tile*0.06

                    # glow behind glyph (soft white)
                    if shimmer > 160:
                        try:
                            draw.text((px+0.6, py+0.6), glyph, font=font, fill=(shimmer, shimmer, shimmer, 48))
                        except Exception:
                            pass
                    # main shimmer overlay (semi-transparent white)
                    try:
                        draw.text((px, py), glyph, font=font, fill=(shimmer, shimmer, shimmer, 180 if shimmer>120 else 80))
                    except Exception:
                        pass

            # composite overlay on base (keeps base glyphs intact, shimmer only overlays)
            composed = Image.alpha_composite(base.convert('RGBA'), layer).convert('RGB')
            out.append(composed)
        return out


# -------------------- VideoExporter --------------------
class VideoExporter:
    def __init__(self, out_path, fps=30):
        self.out_path = Path(out_path)
        self.fps = fps

    def write_frames(self, frames, codec=None):
        out = str(self.out_path)
        ext = self.out_path.suffix.lower()
        if ext in ('.mp4', '.mkv', '.webm'):
            # imageio ffmpeg writer
            writer = imageio.get_writer(out, fps=self.fps, codec=codec if codec else 'libx264', quality=8)
            for f in tqdm(frames, desc=f'Writing {out}'):
                writer.append_data(np.array(f))
            writer.close()
        elif ext in ('.gif',):
            # GIF: use imageio mimwrite
            imageio.mimsave(out, [np.array(f) for f in frames], fps=self.fps)
        else:
            raise ValueError('Unsupported output format: ' + ext)
        print(f'[INFO] Wrote {len(frames)} frames to {out}')


# -------------------- CLI --------------------

def parse_args():
	p = argparse.ArgumentParser(description='ASCII Animator - image -> animated ASCII video')
	# make input/output optional so TUI can be used
	p.add_argument('--input', '-i', required=False, help='Input image file')
	p.add_argument('--text', type=str, default=None, help='Render this text to an image and convert (alternative to --input)')
	p.add_argument('--output', '-o', required=False, help='Output file (mp4|gif)')
	p.add_argument('--tile', type=int, default=12, help='Tile size in pixels (controls resolution)')
	p.add_argument('--thumb', type=int, default=12, help='Thumbnail size for matching (px)')
	p.add_argument('--font', type=str, default=None, help='Path to a TTF font with good Unicode coverage')
	p.add_argument('--method', type=str, default='morph', choices=['morph','wave','particle','glitch','flow','disperse','codex'], help='Animation method')
	p.add_argument('--frames', type=int, default=90, help='Number of frames (where applicable)')
	p.add_argument('--fps', type=int, default=30, help='Output FPS')
	p.add_argument('--use-cuda', action='store_true', help='Use CuPy GPU acceleration if available')
	p.add_argument('--use-dx12', action='store_true', help='Attempt to use DX12 (placeholder; requires Python DX12 binding)')
	p.add_argument('--symbols', type=str, default=None, help='Optional custom glyph string (will override default set)')
	p.add_argument('--font-scale', type=float, default=1.0, help='Scale font relative to tile size')
	p.add_argument('--scale', type=float, default=1.0, help='Output resolution scale (>1 for higher resolution)')
	p.add_argument('--max-dim', type=int, default=4000, help='Maximum input image dimension in pixels (default 4000). Minimum enforced 2048.')
	p.add_argument('--tui', action='store_true', help='Launch terminal TUI (BIOS-like)')
	return p.parse_args()


# New: terminal BIOS-style TUI using curses
def launch_terminal_ui(initial_args: argparse.Namespace = None):
    args = initial_args or argparse.Namespace()
    state = {
        'input': getattr(args, 'input', '') or '',
        'output': getattr(args, 'output', '') or '',
        'font': getattr(args, 'font', '') or '',
        'method': getattr(args, 'method', 'codex'),
        'tile': str(getattr(args, 'tile', 12)),
        'thumb': str(getattr(args, 'thumb', 12)),
        'frames': str(getattr(args, 'frames', 90)),
        'fps': str(getattr(args, 'fps', 30)),
        'use_cuda': bool(getattr(args, 'use_cuda', False)),
        'use_dx12': bool(getattr(args, 'use_dx12', False)),
        'status': 'Idle',
        'running': False
    }

    fields = [
        ('Input', 'input'),
        ('Output', 'output'),
        ('Font', 'font'),
        ('Method', 'method'),
        ('Tile', 'tile'),
        ('Thumb', 'thumb'),
        ('Frames', 'frames'),
        ('FPS', 'fps'),
        ('Use CUDA', 'use_cuda'),
        ('Use DX12', 'use_dx12'),
    ]
    methods = ['morph','wave','particle','glitch','flow','disperse','codex']

    # Try to import curses; if unavailable (Windows without windows-curses),
    # fall back to a simple console prompt UI.
    try:
        import curses
        import threading
    except Exception as e:
        print('[WARN] curses module not available:', e)
        print('Fallback: running simple console UI. To enable full TUI install: pip install windows-curses')
        # Simple console prompt UI
        def simple_console_ui():
            print('\n=== ASCII Animator - Console Setup ===')
            for label, key in fields:
                curr = state[key]
                if isinstance(curr, bool):
                    ans = input(f'{label} (y/n) [{ "y" if curr else "n" }]: ').strip().lower()
                    if ans in ('y','n'):
                        state[key] = (ans == 'y')
                else:
                    ans = input(f'{label} [{curr}]: ').strip()
                    if ans != '':
                        state[key] = ans
            # confirm
            if not state['input'] or not state['output']:
                print('Input and output required. Aborting.')
                return
            print('Starting processing... (progress will print below)')
            def cb(msg):
                print('[STATUS]', msg)
            try:
                run_worker = None
                # reuse run_worker logic from TUI scope by duplicating minimal needed part
                ns = argparse.Namespace(
                    input=state['input'],
                    output=state['output'],
                    tile=int(state['tile']),
                    thumb=int(state['thumb']),
                    font=state['font'] or None,
                    method=state['method'],
                    frames=int(state['frames']),
                    fps=int(state['fps']),
                    use_cuda=bool(state['use_cuda']),
                    use_dx12=bool(state['use_dx12']),
                    symbols=None,
                    font_scale=1.0
                )
                run_processing(ns, progress_callback=cb)
                print('Completed.')
            except Exception as ex:
                print('Error during processing:', ex)
        # run fallback and return
        simple_console_ui()
        return

    def run_worker(st, prog_cb):
        ns = argparse.Namespace(
            input=st['input'],
            output=st['output'],
            tile=int(st['tile']),
            thumb=int(st['thumb']),
            font=st['font'] or None,
            method=st['method'],
            frames=int(st['frames']),
            fps=int(st['fps']),
            use_cuda=bool(st['use_cuda']),
            use_dx12=bool(st['use_dx12']),
            symbols=None,
            font_scale=1.0
        )
        run_processing(ns, progress_callback=prog_cb)

    def draw_screen(stdscr):
        curses.curs_set(0)
        h, w = stdscr.getmaxyx()
        title = "ASCII Animator — BIOS Font Manager"
        selected = 0

        def set_status(txt):
            state['status'] = txt
            stdscr.addstr(h-2, 0, ' '*(w-1))
            stdscr.addstr(h-2, 0, f"STATUS: {txt}"[:w-1], curses.A_BOLD)
            stdscr.refresh()

        def prog_cb(msg):
            set_status(msg)

        def render():
            stdscr.clear()
            stdscr.attron(curses.A_REVERSE)
            stdscr.addstr(0, 0, title.center(w)[:w-1])
            stdscr.attroff(curses.A_REVERSE)
            box_y = 2; box_x = 4
            stdscr.addstr(box_y-1, box_x, "+" + "-"*(w-2*box_x-2) + "+")
            for i in range(len(fields)+1):
                stdscr.addstr(box_y+i, box_x, "|" + " "*(w-2*box_x-2) + "|")
            stdscr.addstr(box_y+len(fields)+1, box_x, "+" + "-"*(w-2*box_x-2) + "+")
            for idx, (label, key) in enumerate(fields):
                y = box_y + idx + 0
                val = state[key]
                marker = ">" if idx == selected else " "
                if isinstance(val, bool):
                    # boolean fields shown as YES / NO
                    txt = f"{marker} {label:12}: {'YES' if val else 'NO '}"
                else:
                    txt = f"{marker} {label:12}: {str(val)[:w-box_x-25]}"
                stdscr.addstr(y, box_x+2, txt, curses.A_BOLD if idx == selected else curses.A_NORMAL)
            stdscr.addstr(h-4, 2, "Commands: Enter=edit  Space=toggle  S=start  M=cycle-method  Q=quit")
            stdscr.addstr(h-3, 2, f"Status: {state['status']}"[:w-4])
            stdscr.refresh()

        render()
        while True:
            ch = stdscr.getch()
            if ch in (curses.KEY_UP, ord('k')):
                selected = (selected - 1) % len(fields)
            elif ch in (curses.KEY_DOWN, ord('j')):
                selected = (selected + 1) % len(fields)
            elif ch in (ord('\n'), ord('\r')):
                label, key = fields[selected]
                if isinstance(state[key], bool):
                    state[key] = not state[key]
                else:
                    curses.echo(); curses.curs_set(1)
                    stdscr.addstr(h-5, 2, ' '*(w-4))
                    stdscr.addstr(h-5, 2, f"Edit {label}: ")
                    stdscr.refresh()
                    s = stdscr.getstr(h-5, 12, 200)
                    try:
                        state[key] = s.decode('utf-8')
                    except Exception:
                        state[key] = s if isinstance(s, str) else ''
                    curses.noecho(); curses.curs_set(0)
            elif ch == ord(' '):
                label, key = fields[selected]
                if isinstance(state[key], bool):
                    state[key] = not state[key]
            elif ch in (ord('m'), ord('M')):
                cur = state['method']
                try:
                    i = methods.index(cur)
                    state['method'] = methods[(i+1) % len(methods)]
                except Exception:
                    state['method'] = methods[0]
            elif ch in (ord('s'), ord('S')):
                if not state['input'] or not state['output']:
                    set_status('Set input and output first')
                    continue
                if state['running']:
                    set_status('Already running')
                    continue
                state['running'] = True
                set_status('Starting...')
                def worker():
                    try:
                        run_worker(state, prog_cb)
                        set_status('Completed')
                    except Exception as e:
                        set_status(f'Error: {e}')
                    finally:
                        state['running'] = False
                threading.Thread(target=worker, daemon=True).start()
            elif ch in (ord('q'), ord('Q')):
                if state['running']:
                    set_status('Cannot quit while running')
                else:
                    break
            render()

    curses.wrapper(draw_screen)

# New: extract main processing into a reusable function for CLI + GUI
def run_processing(args, progress_callback=None):
    """
    Run the core processing (atlas build, conversion, animation, export).
    If progress_callback provided, call it with short status strings.
    """
    def report(s):
        if progress_callback:
            try:
                progress_callback(s)
            except Exception:
                pass

    # validate output and source (either input file or text)
    if not getattr(args, 'output', None):
        raise ValueError('output must be specified')
    if not getattr(args, 'input', None) and not getattr(args, 'text', None):
        raise ValueError('Either --input or --text must be specified')

    in_path = Path(args.input) if getattr(args, 'input', None) else None
    out_path = Path(args.output)
    if in_path is not None and not in_path.exists():
        raise FileNotFoundError(f'Input file not found: {in_path}')

    report('Preparing glyph atlas...')
    if args.symbols:
        glyphs = list(args.symbols)
    else:
        glyphs = None
    atlas = GlyphAtlas(glyphs=glyphs, thumb_size=(args.thumb, args.thumb), font_path=args.font, font_scale=args.font_scale)
    atlas.build(use_gpu=args.use_cuda)

    # compute effective tile for target scale: scale>1 -> smaller tile -> higher res
    effective_tile = max(4, int(max(1, args.tile) / max(1e-6, float(args.scale))))
    report(f'Using tile size {effective_tile} (requested {args.tile} scale {args.scale})')

    report('Preparing converter...')
    conv = AsciiConverter(atlas, tile_size=effective_tile, thumb_size=(args.thumb, args.thumb), use_gpu=args.use_cuda, use_dx12=getattr(args, 'use_dx12', False))

    # Load or render source image
    report('Preparing source image...')
    if getattr(args, 'text', None):
        # render text into an image using effective tile to pick a sensible font size
        font_size = max(12, int(effective_tile * 3 * float(getattr(args, 'font_scale', 1.0))))
        report('Rendering text to image...')
        img = text2ascii.render_text_to_image(args.text, font_path=args.font, font_size=font_size)
    else:
        report('Loading image from file...')
        img = Image.open(str(in_path)).convert('RGBA')

    # clamp by max_dim as before
    user_max = int(getattr(args, 'max_dim', 4000))
    max_dim = max(2048, user_max)
    if max(img.size) > max_dim:
        scale = max_dim / max(img.size)
        new_size = (int(img.width*scale), int(img.height*scale))
        report(f'Resizing input to {new_size} (max_dim={max_dim})')
        img = img.resize(new_size, resample=Image.LANCZOS)

    report('Converting image to glyph grid (initial pass)...')
    glyph_grid, gw, gh = conv.image_to_grid(img)
    report(f'Initial grid: {gw}x{gh}')

    # adaptive atlas
    report('Analyzing glyph usage...')
    usage = {}
    for cell in glyph_grid:
        if cell is None: continue
        g = cell['glyph']
        usage[g] = usage.get(g, 0) + 1
    used_glyphs_sorted = sorted(usage.items(), key=lambda kv: kv[1], reverse=True)
    used_glyphs = [kv[0] for kv in used_glyphs_sorted]
    K = max(32, min(len(used_glyphs), 512))
    reduced_set = used_glyphs[:K]

    if 0 < len(reduced_set) < len(atlas.glyphs) * 0.9:
        report(f'Rebuilding atlas with top {len(reduced_set)} glyphs...')
        atlas = GlyphAtlas(glyphs=reduced_set, thumb_size=(args.thumb, args.thumb), font_path=args.font, font_scale=args.font_scale)
        atlas.build(use_gpu=args.use_cuda)
        # IMPORTANT: recreate converter with same effective_tile (keep resolution)
        conv = AsciiConverter(atlas, tile_size=effective_tile, thumb_size=(args.thumb, args.thumb), use_gpu=args.use_cuda, use_dx12=getattr(args, 'use_dx12', False))
        report('Re-converting image with specialized atlas...')
        glyph_grid, gw, gh = conv.image_to_grid(img)
        report(f'Final grid: {gw}x{gh} (specialized)')
    else:
        report('Adaptive atlas not applied')

    report('Generating frames...')
    animator = Animator(conv)
    # cache base ASCII image to stabilize animation (prevents edge-recompute glitches)
    animator.set_base(glyph_grid, gw, gh)
    # also expose animator on converter for CodexShimmer fallback lookup
    conv._animator = animator

    method = args.method
    frames = []
    if method == 'morph':
        frames = animator.morph_frames(glyph_grid, gw, gh, frames=args.frames)
    elif method == 'wave':
        frames = animator.wave_frames(glyph_grid, gw, gh, frames=args.frames)
    elif method == 'particle':
        frames = animator.particle_frames(glyph_grid, gw, gh, frames=args.frames)
    elif method == 'glitch':
        frames = animator.glitch_frames(glyph_grid, gw, gh, frames=args.frames)
    elif method == 'flow':
        frames = animator.flow_frames(glyph_grid, gw, gh, frames=args.frames)
    elif method == 'disperse':
        frames = animator.disperse_frames(glyph_grid, gw, gh, frames=args.frames)
    elif method == 'codex':
        codex = CodexShimmer(conv, cycle_speed=6.0, chaos=0.35)
        frames = codex.frames(glyph_grid, gw, gh, frames=args.frames)
    else:
        raise ValueError('Unknown method')

    report('Exporting video...')
    exporter = VideoExporter(out_path, fps=args.fps)
    exporter.write_frames(frames)
    report('Done')
    return str(out_path)

# replace main to run CLI only (no auto UI)
def main():
    args = parse_args()
    # If user explicitly requests the terminal UI, launch it and return.
    if getattr(args, 'tui', False):
        launch_terminal_ui(initial_args=args)
        return

    # Non-TUI (CLI) mode requires either --input or --text, and --output.
    if not args.input and not args.text:
        print('For CLI mode you must provide --input or --text or use --tui')
        return

    if not args.output:
        print('For CLI mode you must provide --output or use --tui')
        return

    try:
        run_processing(args, progress_callback=lambda s: print('[STATUS]', s))
    except Exception as e:
        print('Error:', e)
        sys.exit(1)


if __name__ == '__main__':
    main()

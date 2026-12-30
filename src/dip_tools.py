# EXPORT_DIP: 01_contract
# Step 1 — Validation and common helpers
"""Self-implemented classical DIP tools for Problem 2.

Images: nonempty 2-D uint8, 0=dark, 255=light.
Binary images: 0=ink, 255=background. No GT is accepted by a tool.
"""
from __future__ import annotations
import json
import math
import numbers
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

INK = np.uint8(0)
BACKGROUND = np.uint8(255)

def require_gray(image):
    """Reject accidental RGB, floating point, empty, or non-byte inputs."""
    array = np.asarray(image)
    if array.ndim != 2 or array.size == 0 or array.dtype != np.uint8:
        raise ValueError("Expected a nonempty 2-D uint8 grayscale image.")
    return array

def is_binary(image):
    a = require_gray(image)
    return bool(np.all((a == 0) | (a == 255)))

def require_binary(image):
    a = require_gray(image)
    if not is_binary(a):
        raise ValueError("Expected a binary image encoded with pixels 0 and 255.")
    return a

def _bounded_int(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer.")
    value = int(value)
    if not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}].")
    return value

def _bounded_float(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite number.")
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}].")
    return value

def _odd_window(value, name="window_size", high=101):
    value = _bounded_int(value, name, 3, high)
    if value % 2 != 1:
        raise ValueError(f"{name} must be odd.")
    return value

def _to_uint8(array):
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)

def _histogram(image):
    return np.bincount(require_gray(image).ravel(), minlength=256).astype(np.int64)

def _hist_quantile(hist, q):
    """Nearest-rank quantile from a 256-bin histogram; q in [0,1]."""
    count = int(hist.sum())
    rank = max(1, int(math.ceil(q * count)))
    return int(np.searchsorted(np.cumsum(hist), rank, side="left"))

def _stage(image, stage=None):
    if stage is None:
        return "binary" if is_binary(image) else "grayscale"
    if stage not in ("grayscale", "binary"):
        raise ValueError("stage must be grayscale or binary.")
    if stage == "binary":
        require_binary(image)
    else:
        require_gray(image)
    return stage

# EXPORT_DIP: 02_illumination
# Step 2A — Tile background estimate and normalize
# A robust bright-quantile background estimator, followed by linear interpolation.
def background_grid(image, tile_size=64, quantile=0.85):
    """Estimate paper intensity per tile, avoiding most dark foreground strokes."""
    a = require_gray(image)
    tile_size = _bounded_int(tile_size, "tile_size", 8, 512)
    quantile = _bounded_float(quantile, "quantile", 0.50, 0.99)
    h, w = a.shape
    # Partition the page into tiles; handle partial edge tiles.
    ys = list(range(0, h, tile_size)) + [h]
    xs = list(range(0, w, tile_size)) + [w]
    centers_y = (np.asarray(ys[:-1]) + np.asarray(ys[1:]) - 1) / 2.0
    centers_x = (np.asarray(xs[:-1]) + np.asarray(xs[1:]) - 1) / 2.0
    grid = np.empty((len(ys) - 1, len(xs) - 1), dtype=np.float32)
    for iy, (top, bottom) in enumerate(zip(ys[:-1], ys[1:])):
        for ix, (left, right) in enumerate(zip(xs[:-1], xs[1:])):
            # Bright percentile is more robust than max(pixel) to isolated bright noise.
            hist = _histogram(a[top:bottom, left:right])
            grid[iy, ix] = _hist_quantile(hist, quantile)
    return grid, centers_y, centers_x

def _background_stats(grid):
    p10, p50, p90 = (float(v) for v in np.percentile(grid, [10, 50, 90]))
    spread = (p90 - p10) / 255.0
    return {
        "bg_uniformity": float(np.clip(1.0 - spread, 0.0, 1.0)),
        "bg_spread_01": float(spread),
        "bg_median_01": float(p50 / 255.0),
        "estimated_bg_min": float(grid.min()),
        "estimated_bg_max": float(grid.max()),
    }

def estimate_background_map(image, tile_size=64, quantile=0.85):
    """Interpolate tile-center values across the image; edge values extend outward."""
    a = require_gray(image)
    grid, cy, cx = background_grid(a, tile_size, quantile)
    h, w = a.shape
    x = np.arange(w)
    y = np.arange(h)
    # Interpolate across columns, then across rows.
    horizontal = np.stack([np.interp(x, cx, row) for row in grid]).astype(np.float32)
    background = np.empty((h, w), dtype=np.float32)
    for column in range(w):
        background[:, column] = np.interp(y, cy, horizontal[:, column])
    return background, _background_stats(grid)

def _estimate_illumination_core(image, tile_size=64, quantile=0.85):
    a = require_gray(image)
    grid, _, _ = background_grid(a, tile_size, quantile)
    # Measurement-only tool: never mutate or enhance the input.
    return a.copy(), _background_stats(grid)

def _background_normalize_core(image, tile_size=64, quantile=0.85, target_level=245):
    a = require_gray(image)
    target_level = _bounded_int(target_level, "target_level", 200, 255)
    bg, before = estimate_background_map(a, tile_size, quantile)
    # A denominator floor prevents unreliable huge gains in very dark areas.
    denominator_floor = 32.0
    out = _to_uint8(a.astype(np.float32) * (target_level / np.maximum(bg, denominator_floor)))
    return out, {"background_before": before,
                 "denominator_floor": denominator_floor, "target_level": target_level}

# EXPORT_DIP: 03_otsu
# Step 3A — Otsu from histogram statistics
def otsu_threshold(image):
    """Maximize between-class variance for threshold t, classes <=t and >t."""
    hist = _histogram(image).astype(np.float64)
    # Step 1: normalize the histogram to probabilities.
    p = hist / hist.sum()
    levels = np.arange(256, dtype=np.float64)
    omega = np.cumsum(p)                 # weight of the lower-intensity class
    partial_mean = np.cumsum(p * levels)
    global_mean = partial_mean[-1]
    # Step 2: exclude thresholds with an empty class.
    denominator = omega * (1.0 - omega)
    valid = denominator > 1e-15
    # t=255 cannot separate two nonempty classes.
    valid[-1] = False
    if not valid.any():
        return None
    variance = np.full(256, -np.inf, dtype=np.float64)
    variance[valid] = (global_mean * omega[valid] - partial_mean[valid]) ** 2 / denominator[valid]
    # On ties choose the first maximizing threshold (deterministic).
    return int(np.argmax(variance))

def _otsu_core(image):
    a = require_gray(image)
    threshold = otsu_threshold(a)
    if threshold is None:
        # Constant image: no evidence for two classes. Report the degeneracy.
        out = np.full(a.shape, BACKGROUND, dtype=np.uint8)
        return out, {"threshold": None, "degenerate": True}
    out = np.where(a <= threshold, INK, BACKGROUND).astype(np.uint8)
    return out, {"threshold": threshold, "degenerate": False}

# EXPORT_DIP: 04_local_thresholds
# Step 4A — Integral-image statistics and adaptive thresholds
def _window_totals(patch, window_size, square=False):
    """Summed-area table: four corners give each window sum in O(1)."""
    h, w = patch.shape
    # Step 1: cumulative sum with a zero sentinel border.
    integral = np.zeros((h + 1, w + 1), dtype=np.float64)
    integral[1:, 1:] = patch
    if square:
        np.square(integral[1:, 1:], out=integral[1:, 1:])
    np.cumsum(integral, axis=0, out=integral)
    np.cumsum(integral, axis=1, out=integral)
    # Step 2: apply the four-corner rectangle formula.
    k = window_size
    return (integral[k:, k:] - integral[:-k, k:]
            - integral[k:, :-k] + integral[:-k, :-k])

def _local_stats_strips(image, window_size):
    """Compute population mean/std for each full window, with replicate borders.
    Process row strips so very wide/high-resolution documents remain manageable.
    """
    a = require_gray(image)
    k = _odd_window(window_size)
    radius = k // 2
    padded = np.pad(a, radius, mode="edge")
    h, w = a.shape
    rows = max(1, min(256, 1_000_000 // (w + 2 * radius)))
    n = float(k * k)
    for start in range(0, h, rows):
        end = min(h, start + rows)
        patch = padded[start:end + 2 * radius, :]
        sums = _window_totals(patch, k)
        sums_squared = _window_totals(patch, k, square=True)
        mean = sums / n
        variance = np.maximum(sums_squared / n - mean * mean, 0.0)
        yield start, end, mean, np.sqrt(variance)

def local_mean_std(image, window_size=25):
    """Teaching/testing helper. Thresholding itself avoids storing both full maps."""
    a = require_gray(image)
    mean = np.empty(a.shape, dtype=np.float64)
    std = np.empty(a.shape, dtype=np.float64)
    for start, end, m, s in _local_stats_strips(a, window_size):
        mean[start:end] = m
        std[start:end] = s
    return mean, std

def _adaptive_core(image, method, window_size, k, R=128.0):
    a = require_gray(image)
    window_size = _odd_window(window_size)
    if method == "sauvola":
        k = _bounded_float(k, "k", 0.0, 1.0)
        R = _bounded_float(R, "R", 1.0, 255.0)
    elif method == "niblack":
        k = _bounded_float(k, "k", -1.0, 1.0)
    else:
        raise ValueError(f"Unknown adaptive threshold method: {method}")
    out = np.empty_like(a)
    t_min, t_max, t_sum = float("inf"), float("-inf"), 0.0
    for start, end, mean, std in _local_stats_strips(a, window_size):
        if method == "sauvola":
            threshold = mean * (1.0 + k * (std / R - 1.0))
        else:
            # This code uses the signed-k convention T = m + k*s (k is usually negative).
            threshold = mean + k * std
        # Dark document ink uses strict <. Exactly constant local regions stay white.
        out[start:end] = np.where(a[start:end] < threshold, INK, BACKGROUND)
        t_min = min(t_min, float(threshold.min()))
        t_max = max(t_max, float(threshold.max()))
        t_sum += float(threshold.sum())
    details = {"threshold_min": t_min, "threshold_max": t_max,
               "threshold_mean": t_sum / a.size, "window_size": window_size, "k": k}
    if method == "sauvola":
        details["R"] = R
    return out, details

def _sauvola_core(image, window_size=35, k=0.20):
    return _adaptive_core(image, "sauvola", window_size, k, R=128.0)

def _niblack_core(image, window_size=35, k=-0.20):
    return _adaptive_core(image, "niblack", window_size, k)

# EXPORT_DIP: 05_spatial_morphology
# Step 5A — Median filter, dilation, erosion and closing
def _median_denoise_core(image, window_size=3):
    a = require_gray(image)
    k = _odd_window(window_size, high=9)
    r = k // 2
    padded = np.pad(a, r, mode="edge")
    h, w = a.shape
    out = np.empty_like(a)
    # Bounded temporary matrix; uint8 partition picks the middle order statistic.
    block_rows = max(1, min(128, 2_000_000 // max(w * k * k, 1)))
    middle = k * k // 2
    for start in range(0, h, block_rows):
        end = min(h, start + block_rows)
        windows = sliding_window_view(padded[start:end + 2 * r], (k, k))
        flattened = np.array(windows.reshape(end-start, w, k*k), copy=True)
        flattened.partition(middle, axis=-1)
        out[start:end] = flattened[:, :, middle]
    return out, {"window_size": k}

def _binary_morph(foreground, kernel_size, operation):
    """Square structuring element; logical OR=dilation, AND=erosion.
    Replicate edge padding makes the boundary convention explicit.
    """
    k = _odd_window(kernel_size, "kernel_size", high=9)
    fg = np.asarray(foreground, dtype=bool)
    r = k // 2
    padded = np.pad(fg, r, mode="edge")
    h, w = fg.shape
    if operation == "dilate":
        result = np.zeros_like(fg)
        combine = np.logical_or
    elif operation == "erode":
        result = np.ones_like(fg)
        combine = np.logical_and
    else:
        raise ValueError("operation must be dilate or erode")
    for dy in range(k):
        for dx in range(k):
            combine(result, padded[dy:dy+h, dx:dx+w], out=result)
    return result

def binary_dilate(image, kernel_size=3):
    fg = require_binary(image) == INK
    return np.where(_binary_morph(fg, kernel_size, "dilate"), INK, BACKGROUND).astype(np.uint8)

def binary_erode(image, kernel_size=3):
    fg = require_binary(image) == INK
    return np.where(_binary_morph(fg, kernel_size, "erode"), INK, BACKGROUND).astype(np.uint8)

def _morph_close_core(image, kernel_size=3, iterations=1):
    a = require_binary(image)
    k = _odd_window(kernel_size, "kernel_size", high=9)
    iterations = _bounded_int(iterations, "iterations", 1, 3)
    fg = a == INK
    # Morphological closing = dilation followed by erosion.
    # Multiple iterations mean n dilations followed by n erosions.
    for _ in range(iterations):
        fg = _binary_morph(fg, k, "dilate")
    for _ in range(iterations):
        fg = _binary_morph(fg, k, "erode")
    out = np.where(fg, INK, BACKGROUND).astype(np.uint8)
    return out, {"kernel_size": k, "iterations": iterations}

# EXPORT_DIP: 06_binary_measurements
# Step 6A — Connected components and stroke measurements

def connected_component_areas(image):
    """Self-implemented 8-connected component areas using row runs + union-find.

    A run is a half-open foreground interval [start,end). Adjacent rows connect
    when their runs overlap or touch diagonally. Union by size/path compression
    avoids pixel-by-pixel recursive flood fill.
    """
    fg = require_binary(image) == INK
    parent, sizes = [], []
    previous = []

    def find(label):
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    def union(a, b):
        a, b = find(a), find(b)
        if a == b:
            return
        if sizes[a] < sizes[b]:
            a, b = b, a
        parent[b] = a
        sizes[a] += sizes[b]

    for row in fg:
        # Find starts and ends of foreground runs.
        cuts = np.flatnonzero(np.diff(np.concatenate(([False], row, [False]))))
        current = []
        prev_index = 0
        for start, end in zip(cuts[0::2], cuts[1::2]):
            start, end = int(start), int(end)
            label = len(parent)
            parent.append(label)
            sizes.append(end - start)
            # Connect overlapping or diagonally touching previous runs.
            while prev_index < len(previous) and previous[prev_index][1] < start:
                prev_index += 1
            j = prev_index
            while j < len(previous) and previous[j][0] <= end:
                union(label, previous[j][2])
                j += 1
            current.append((start, end, label))
        previous = current
    return np.asarray([sizes[i] for i, p in enumerate(parent) if i == p], dtype=np.int64)

def _axis_run_lengths(mask, dtype):
    """Length of the contiguous foreground run containing each foreground pixel."""
    h, w = mask.shape
    positions = np.arange(w, dtype=np.int32)[None, :]
    out = np.zeros(mask.shape, dtype=dtype)
    rows = max(1, min(128, 500_000 // max(w, 1)))
    for start in range(0, h, rows):
        end = min(h, start + rows)
        block = mask[start:end]
        left_bg = np.maximum.accumulate(np.where(block, -1, positions), axis=1)
        right_bg = np.minimum.accumulate(np.where(block, w, positions)[:, ::-1],
                                         axis=1)[:, ::-1]
        lengths = right_bg - left_bg - 1
        lengths[~block] = 0
        out[start:end] = lengths
    return out

def stroke_width_statistics(image):
    """Directional stroke-width proxy: min(horizontal run, vertical run).
    It is not an exact Euclidean stroke-width transform; useful as a consistency
    measurement on text and deliberately independent of language/ground truth.
    """
    fg = require_binary(image) == INK
    if not fg.any():
        return {"stroke_width_median": 0.0, "stroke_width_iqr": 0.0,
                "stroke_width_consistency": 0.0}
    dtype = np.uint16 if max(fg.shape) <= 65535 else np.uint32
    horizontal = _axis_run_lengths(fg, dtype)
    vertical = _axis_run_lengths(fg.T, dtype).T
    # Use the shorter directional run as a width proxy.
    np.minimum(horizontal, vertical, out=horizontal)
    q25, median, q75 = (float(v) for v in np.percentile(horizontal[fg], [25, 50, 75]))
    iqr = q75 - q25
    return {"stroke_width_median": median, "stroke_width_iqr": iqr,
            "stroke_width_consistency": float(1.0 / (1.0 + iqr / max(median, 1e-9)))}

def _stroke_width_check_core(image):
    a = require_binary(image)
    # The public observation layer computes the actual measurement once.
    return a.copy(), {"method": "minimum horizontal/vertical foreground run length"}

def _binary_measurements(image):
    a = require_binary(image)
    fg = a == INK
    n_fg = int(fg.sum())
    areas = connected_component_areas(a)
    assert int(areas.sum()) == n_fg
    tiny = areas[areas <= 3]
    largest = int(areas.max()) if areas.size else 0
    # Count border pixels once, including the special single-row/column cases.
    h, w = fg.shape
    border = int(fg[0, :].sum())
    if h > 1:
        border += int(fg[-1, :].sum())
    if h > 2:
        border += int(fg[1:-1, 0].sum())
        if w > 1:
            border += int(fg[1:-1, -1].sum())
    area_bins = [(1, 1), (2, 4), (5, 16), (17, 64), (65, 256)]
    component_hist = {f"{lo}-{hi}": int(np.count_nonzero((areas >= lo) & (areas <= hi)))
                      for lo, hi in area_bins}
    component_hist["257+"] = int(np.count_nonzero(areas >= 257))
    return {
        "foreground_ratio": float(n_fg / a.size),
        "component_count": int(areas.size),
        "component_size_histogram": component_hist,
        "tiny_component_count": int(tiny.size),
        "tiny_component_pixel_fraction": float(tiny.sum() / max(n_fg, 1)),
        "largest_component_foreground_fraction": float(largest / max(n_fg, 1)),
        "largest_component_image_fraction": float(largest / a.size),
        "border_foreground_fraction": float(border / max(n_fg, 1)),
        **stroke_width_statistics(a)
    }

# EXPORT_DIP: 07_observation
# Step 7A — Stage-aware observation JSON
def observe_image(image, stage=None):
    """One consistent compact JSON-compatible observation for both B3 and B4.

    Grayscale: illumination/contrast measurements; binary: components & strokes.
    None represents a not-applicable measurement (not an invented zero).
    """
    a = require_gray(image)
    stage = _stage(a, stage)
    # Common measurements for both processing stages.
    hist = _histogram(a).astype(np.float64)
    intensity = np.arange(256, dtype=np.float64)
    mean = float(hist @ intensity / a.size)
    std = math.sqrt(max(float(hist @ (intensity * intensity) / a.size) - mean * mean, 0.0))
    p01 = _hist_quantile(hist, 0.01)
    p05 = _hist_quantile(hist, 0.05)
    p95 = _hist_quantile(hist, 0.95)
    p99 = _hist_quantile(hist, 0.99)
    work = a.astype(np.int16)
    edge_sum, edge_n = 0, 0
    if a.shape[0] > 1:
        d = np.abs(np.diff(work, axis=0))
        edge_sum += int(d.sum(dtype=np.int64)); edge_n += d.size
    if a.shape[1] > 1:
        d = np.abs(np.diff(work, axis=1))
        edge_sum += int(d.sum(dtype=np.int64)); edge_n += d.size
    result = {
        "stage": stage, "height": int(a.shape[0]), "width": int(a.shape[1]),
        "gray_mean_01": mean / 255.0, "gray_std_01": std / 255.0,
        "contrast_01": (p95 - p05) / 255.0,
        "wide_contrast_01": (p99 - p01) / 255.0,
        "neighbor_difference_01": float(edge_sum / max(edge_n, 1) / 255.0),
        "bg_uniformity": None, "bg_spread_01": None, "bg_median_01": None,
        "foreground_ratio": None, "component_count": None,
        "component_size_histogram": None, "tiny_component_count": None,
        "tiny_component_pixel_fraction": None,
        "largest_component_foreground_fraction": None,
        "largest_component_image_fraction": None, "border_foreground_fraction": None,
        "stroke_width_median": None, "stroke_width_iqr": None,
        "stroke_width_consistency": None,
    }
    # Add only measurements appropriate to the current stage.
    if stage == "grayscale":
        grid, _, _ = background_grid(a, tile_size=64, quantile=0.85)
        stats = _background_stats(grid)
        for key in ("bg_uniformity", "bg_spread_01", "bg_median_01"):
            result[key] = stats[key]
    else:
        result.update(_binary_measurements(a))
    # Force strict JSON serialization now, not at LLM call time.
    json.dumps(result, allow_nan=False)
    return result

def _tool_result(name, output, stage, params, details):
    out = require_gray(output)
    result = observe_image(out, stage=stage)
    result["tool_name"] = name
    result["tool_params"] = dict(params)
    result["tool_details"] = details
    json.dumps(result, allow_nan=False)
    return out, result

# EXPORT_DIP: 08_public_tools
# Step 8A — Standard public function wrappers
# Public function interface: processed image AND a measurement dictionary.
def estimate_illumination(image, tile_size=64, quantile=0.85):
    out, details = _estimate_illumination_core(image, tile_size, quantile)
    return _tool_result("estimate_illumination", out, "grayscale",
                        {"tile_size": int(tile_size), "quantile": float(quantile)}, details)

def background_normalize(image, tile_size=64, quantile=0.85, target_level=245):
    out, details = _background_normalize_core(image, tile_size, quantile, target_level)
    return _tool_result("background_normalize", out, "grayscale",
                        {"tile_size": int(tile_size), "quantile": float(quantile),
                         "target_level": int(target_level)}, details)

def otsu(image):
    out, details = _otsu_core(image)
    return _tool_result("otsu", out, "binary", {}, details)

def sauvola(image, window_size=35, k=0.20):
    out, details = _sauvola_core(image, window_size, k)
    return _tool_result("sauvola", out, "binary",
                        {"window_size": int(window_size), "k": float(k)}, details)

def niblack(image, window_size=35, k=-0.20):
    out, details = _niblack_core(image, window_size, k)
    return _tool_result("niblack", out, "binary",
                        {"window_size": int(window_size), "k": float(k)}, details)

def median_denoise(image, window_size=3, stage=None):
    stage = _stage(image, stage)
    out, details = _median_denoise_core(image, window_size)
    return _tool_result("median_denoise", out, stage, {"window_size": int(window_size)}, details)

def morph_close(image, kernel_size=3, iterations=1):
    out, details = _morph_close_core(image, kernel_size, iterations)
    return _tool_result("morph_close", out, "binary",
                        {"kernel_size": int(kernel_size), "iterations": int(iterations)}, details)

def stroke_width_check(image):
    out, details = _stroke_width_check_core(image)
    return _tool_result("stroke_width_check", out, "binary", {}, details)

# EXPORT_DIP: 09_registry
# Step 9A — Register tools and validate function calls
# Fixed, finite action options shared by future B3/B4. These are development
# starting points, not validated universal rules or ground-truth information.

def _parameter(kind, choices, default):
    return {"type": kind, "choices": list(choices), "default": default}

TOOL_SPECS = {
    "estimate_illumination": {
        "description": "Measure tile-based background illumination; no image modification.",
        "allowed_stages": ["grayscale"], "output_stage": "grayscale",
        "parameters": {"tile_size": _parameter("integer", [32,64,96,128], 64),
                       "quantile": _parameter("number", [0.80,0.85,0.90], 0.85)}},
    "background_normalize": {
        "description": "Normalize pixel intensities using an interpolated paper-background map.",
        "allowed_stages": ["grayscale"], "output_stage": "grayscale",
        "parameters": {"tile_size": _parameter("integer", [32,64,96,128], 64),
                       "quantile": _parameter("number", [0.80,0.85,0.90], 0.85),
                       "target_level": _parameter("integer", [235,245,255], 245)}},
    "otsu": {"description": "Global histogram threshold maximizing between-class variance.",
             "allowed_stages": ["grayscale"], "output_stage": "binary", "parameters": {}},
    "sauvola": {"description": "Adaptive threshold using local mean and std, R=128.",
                "allowed_stages": ["grayscale"], "output_stage": "binary",
                "parameters": {"window_size": _parameter("integer", [15,25,35,51,75], 35),
                               "k": _parameter("number", [0.1,0.2,0.3,0.4], 0.2)}},
    "niblack": {"description": "Adaptive threshold T=m+k*s; signed k.",
                "allowed_stages": ["grayscale"], "output_stage": "binary",
                "parameters": {"window_size": _parameter("integer", [15,25,35,51,75], 35),
                               "k": _parameter("number", [-0.3,-0.2,-0.1,0.0], -0.2)}},
    "median_denoise": {"description": "Median filter; retain input processing stage.",
                      "allowed_stages": ["grayscale","binary"], "output_stage": "same",
                      "parameters": {"window_size": _parameter("integer", [3,5], 3)}},
    "morph_close": {"description": "Foreground dilation then erosion to bridge small gaps.",
                   "allowed_stages": ["binary"], "output_stage": "binary",
                   "parameters": {"kernel_size": _parameter("integer", [3,5], 3),
                                  "iterations": _parameter("integer", [1,2], 1)}},
    "stroke_width_check": {"description": "Measure binary stroke-width consistency; no modification.",
                           "allowed_stages": ["binary"], "output_stage": "binary", "parameters": {}},
}
TOOL_REGISTRY = {
    "estimate_illumination": estimate_illumination,
    "background_normalize": background_normalize, "otsu": otsu,
    "sauvola": sauvola, "niblack": niblack,
    "median_denoise": median_denoise, "morph_close": morph_close,
    "stroke_width_check": stroke_width_check,
}
_CORE_REGISTRY = {
    "estimate_illumination": _estimate_illumination_core,
    "background_normalize": _background_normalize_core, "otsu": _otsu_core,
    "sauvola": _sauvola_core, "niblack": _niblack_core,
    "median_denoise": _median_denoise_core, "morph_close": _morph_close_core,
    "stroke_width_check": _stroke_width_check_core,
}

def available_tools(stage):
    if stage not in ("grayscale", "binary"):
        raise ValueError("Unknown stage.")
    return [name for name, spec in TOOL_SPECS.items() if stage in spec["allowed_stages"]]

def validate_tool_params(name, params=None):
    if name not in TOOL_SPECS:
        raise ValueError(f"Unknown tool: {name!r}")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ValueError("Tool parameters must be a dictionary.")
    schema = TOOL_SPECS[name]["parameters"]
    unknown = set(params) - set(schema)
    if unknown:
        raise ValueError(f"Unsupported parameters for {name}: {sorted(unknown, key=str)}")
    # Accept only explicitly allowed numeric parameter values.
    validated = {}
    for field, spec in schema.items():
        value = params.get(field, spec["default"])
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{field} cannot be boolean.")
        if spec["type"] == "integer":
            if not isinstance(value, numbers.Integral):
                raise ValueError(f"{field} must be an integer.")
            value = int(value)
        else:
            if not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
                raise ValueError(f"{field} must be a finite number.")
            value = float(value)
        if value not in spec["choices"]:
            raise ValueError(f"{field}={value} not in allowed options {spec['choices']}")
        validated[field] = value
    return validated

def _execute_core(name, image, params, stage):
    a = require_gray(image)
    stage = _stage(a, stage)
    validated = validate_tool_params(name, params)
    spec = TOOL_SPECS[name]
    if stage not in spec["allowed_stages"]:
        raise ValueError(f"{name} cannot run at {stage} stage.")
    # Execute the known local function, never arbitrary code.
    out, details = _CORE_REGISTRY[name](a, **validated)
    output_stage = stage if spec["output_stage"] == "same" else spec["output_stage"]
    out = require_gray(out)
    if out.shape != a.shape:
        raise ValueError(f"{name} unexpectedly changed image dimensions.")
    if output_stage == "binary":
        require_binary(out)
    return out, output_stage, validated, details

def run_tool(name, image, params=None, stage=None):
    """Safe dispatcher for later LangGraph nodes. No eval/exec or arbitrary tools.

    Always pass the known stage from the agent State (including when an input
    grayscale image happens to contain only 0/255). Image data stays local.
    """
    a = require_gray(image)
    stage = _stage(a, stage)
    out, output_stage, validated, details = _execute_core(name, a, params, stage)
    return _tool_result(name, out, output_stage, validated, details)

# EXPORT_DIP: 10_fixed_pipeline
# Step 11A — Define B2 candidate action lists
# B2 selects ONE entire conventional sequence on dev data and never adapts it.
# All candidate actions are exactly the same pixel algorithms registered above.

B2_CANDIDATES = {
    "global_otsu": [{"tool":"otsu","params":{}}],
    "median_otsu": [{"tool":"median_denoise","params":{"window_size":3}},
                    {"tool":"otsu","params":{}}],
    "normalize_otsu": [{"tool":"background_normalize","params":{"tile_size":64,"quantile":0.85,"target_level":245}},
                       {"tool":"otsu","params":{}}],
    "normalize_sauvola": [{"tool":"background_normalize","params":{"tile_size":64,"quantile":0.85,"target_level":245}},
                          {"tool":"sauvola","params":{"window_size":35,"k":0.2}}],
    "median_normalize_sauvola": [{"tool":"median_denoise","params":{"window_size":3}},
                                 {"tool":"background_normalize","params":{"tile_size":64,"quantile":0.85,"target_level":245}},
                                 {"tool":"sauvola","params":{"window_size":35,"k":0.2}}],
    "normalize_niblack": [{"tool":"background_normalize","params":{"tile_size":64,"quantile":0.85,"target_level":245}},
                          {"tool":"niblack","params":{"window_size":35,"k":-0.2}}],
}

def run_pipeline_pixels(image, actions):
    """Same validated cores as run_tool, without intermediate observations.
    B2 and later finite Oracle searches need no adaptive decisions.
    """
    current = require_gray(image).copy()
    stage = "grayscale"
    if not isinstance(actions, (list, tuple)) or not actions:
        raise ValueError("Pass a nonempty sequence of fixed actions.")
    for action in actions:
        if not isinstance(action, dict) or set(action) != {"tool","params"}:
            raise ValueError("Each fixed action needs tool and params keys.")
        current, stage, _, _ = _execute_core(action["tool"], current, action["params"], stage)
    if stage != "binary":
        raise ValueError("A binarization pipeline must end at the binary stage.")
    return require_binary(current)

def fixed_pipeline(image, actions):
    """Final B2 interface: use the exact same selected action list for every image."""
    out = run_pipeline_pixels(image, actions)
    return out, observe_image(out, stage="binary")

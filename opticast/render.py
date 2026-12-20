"""Draw packets in a palette of 2 to 32 colors, and read them back after capture.

The receiver does not compare a cell with black or white. It samples the
palette frames, keeps the color it actually saw for each symbol, and names
later cells by whichever learned color is nearest. A notch in the border is
recognized by being closer to the quiet margin than to the rest of the border,
which stays valid after a color cast.
"""

from __future__ import annotations

import cv2
import numpy as np

from opticast.protocol import (
    BORDER,
    INNER_QUIET,
    MARGIN,
    MODULE_FILL,
    NOTCH_W,
    QUIET,
    Packet,
    Profile,
    bits_row_width,
    build_frame,
    bytes_to_symbols,
    color_count,
    column_beacon,
    decode_bits_value,
    decode_position,
    encode_bits_row,
    encode_position,
    grid_masks,
    packet_from_symbols,
    pattern_cells,
    protect,
    symbol_shape,
    warped_cells,
)

# Painted by the sender only. The reader builds its own dictionary from the
# swatches it measures, so these numbers are not a decode threshold.
PALETTE = np.array(
    [
        [20, 20, 22],
        [246, 246, 244],
        [28, 132, 232],
        [232, 28, 132],
        [132, 232, 78],
        [186, 132, 232],
        [232, 186, 28],
        [78, 232, 186],
        [132, 78, 78],
        [28, 186, 78],
        [132, 28, 186],
        [232, 232, 132],
        [28, 78, 132],
        [232, 78, 28],
        [132, 186, 232],
        [28, 28, 186],
        [24, 216, 242],
        [24, 242, 24],
        [24, 242, 136],
        [96, 136, 136],
        [136, 176, 24],
        [176, 136, 96],
        [176, 216, 176],
        [242, 136, 176],
        [96, 56, 242],
        [24, 176, 176],
        [176, 242, 24],
        [96, 136, 56],
        [96, 242, 242],
        [216, 24, 216],
        [136, 242, 136],
        [96, 242, 24],
    ],
    dtype=np.uint8,
)

SAMPLE = 10
# (0, 0) is the contour itself. The other shifts cover a contour that is a few pixels off
# after a rescale. Ties keep the smaller shift, which is the contour's own rectangle.
_SHIFTS = (0, -1, 1, -2, 2, -3, 3, -4, 4)


def render_symbols(symbols: np.ndarray, profile: Profile) -> np.ndarray:
    rows, cols = symbol_shape(profile)
    if symbols.shape != (rows, cols):
        raise ValueError('symbol grid does not match the profile')
    cell = profile.cell_px
    pattern_cols, pattern_rows = pattern_cells(profile)
    pattern_w, pattern_h = pattern_cols * cell, pattern_rows * cell
    canvas_w, canvas_h = profile.canvas
    quiet = PALETTE[1]
    border = PALETTE[0]
    image = np.empty((canvas_h, canvas_w, 3), np.uint8)
    image[:] = quiet
    pattern = np.empty((pattern_h, pattern_w, 3), np.uint8)
    pattern[:] = quiet

    x0, y0 = QUIET * cell, QUIET * cell
    x1, y1 = (pattern_cols - QUIET) * cell, (pattern_rows - QUIET) * cell
    pattern[y0:y1, x0:x1] = border
    hole = (QUIET + BORDER) * cell
    pattern[hole : pattern_h - hole, hole : pattern_w - hole] = quiet

    inner_cols, _inner_rows = warped_cells(profile)
    notch_w = min(NOTCH_W, max(2, inner_cols - 2 * BORDER))
    notch_c = (inner_cols - notch_w) // 2
    nx0 = (QUIET + notch_c) * cell
    nx1 = (QUIET + notch_c + notch_w) * cell
    ny0 = (QUIET + 1) * cell
    ny1 = (QUIET + BORDER) * cell
    pattern[ny0:ny1, nx0:nx1] = quiet

    inset = int(round(cell * (1.0 - MODULE_FILL) / 2))
    inset = min(inset, max(0, cell // 2 - 1))
    glyph = np.zeros((cell, cell), np.uint8)
    glyph[inset : cell - inset, inset : cell - inset] = 1
    mask = np.kron(np.ones(symbols.shape, np.uint8), glyph).astype(bool)
    colors = np.repeat(np.repeat(PALETTE[symbols], cell, axis=0), cell, axis=1)
    origin = MARGIN * cell
    region = pattern[origin : origin + colors.shape[0], origin : origin + colors.shape[1]]
    region[mask] = colors[mask]

    left = (canvas_w - pattern_w) // 2
    top = (canvas_h - pattern_h) // 2
    image[top : top + pattern_h, left : left + pattern_w] = pattern
    return image


def render_palette(profile: Profile) -> np.ndarray:
    """Bit count on the top row, then two copies of every encoding color."""
    rows, cols = symbol_shape(profile)
    grid = np.zeros((rows, cols), np.uint8)
    grid[0] = encode_bits_row(profile.bits, cols)
    colors = color_count(profile.bits)
    body = rows - 1
    mid = max(1, body // 2)
    edges = np.linspace(0, cols, colors + 1).astype(int)
    for index in range(colors):
        grid[1 : 1 + mid, edges[index] : edges[index + 1]] = index
        grid[1 + mid :, edges[index] : edges[index + 1]] = index
    return render_symbols(grid, profile)


def render_card(profile: Profile, kind: str) -> np.ndarray:
    rows, cols = symbol_shape(profile)
    grid = np.ones((rows, cols), np.uint8)
    if kind == 'start':
        grid[:2, :] = 0
        grid[-2:, :] = 0
        grid[:, :2] = 0
        grid[:, -2:] = 0
    else:
        mid_r = rows // 2
        mid_c = cols // 2
        width = 2 if rows > 8 else 1
        grid[mid_r - 1 : mid_r - 1 + width, :] = 0
        grid[:, mid_c - 1 : mid_c - 1 + width] = 0
    return render_symbols(grid, profile)


def render_packet(kind: int, seq: int, body: bytes, profile: Profile) -> np.ndarray:
    protected = protect(build_frame(kind, seq, body, profile), profile)
    payload = bytes_to_symbols(protected, profile)
    rows, cols = symbol_shape(profile)
    symbols = color_count(profile.bits)
    grid = np.zeros((rows, cols), np.uint8)
    grid[0, 1:] = encode_position(seq, profile.cols, symbols)
    grid[1:, 0] = column_beacon(profile.rows, symbols)
    grid[1:, 1:] = payload
    return render_symbols(grid, profile)


def to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    rgb = frame[:, :, :3]
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def observe_palette(frame: np.ndarray, profile: Profile) -> tuple[np.ndarray, int] | None:
    """Measure the bit count and the encoding colors. Returns (dictionary, bits)."""
    for grid, border, quiet in _color_grids(frame, profile):
        found = _read_palette(grid, border, quiet)
        if found is not None:
            return found
    return None


def extract_packet(
    frame: np.ndarray,
    profiles: list[Profile] | tuple[Profile, ...],
    dictionary: np.ndarray,
) -> Packet | None:
    for profile in profiles:
        for grid, _border, _quiet in _color_grids(frame, profile, dictionary):
            packet = _packet_from_colors(grid, profile, dictionary)
            if packet is not None:
                return packet
    return None


def explain_frame(frame: np.ndarray, profile: Profile) -> str:
    gray = to_gray(frame)
    quads = _candidate_quads(gray)
    if not quads:
        return 'no locator rectangle found'
    grids = _color_grids(frame, profile)
    if not grids:
        return f'quads={len(quads)} but the color grid did not lock'
    return f'quads={len(quads)} grids={len(grids)}'


def _candidate_quads(gray: np.ndarray) -> list[np.ndarray]:
    height, width = gray.shape[:2]
    scale = 1.0
    small = gray
    max_dim = 960
    if max(height, width) > max_dim:
        scale = max_dim / max(height, width)
        small = cv2.resize(
            gray,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    blurred = cv2.GaussianBlur(small, (5, 5), 0)
    quads: list[np.ndarray] = []
    for thresh in (0, 50, 90, 130):
        if thresh == 0:
            _level, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _level, binary = cv2.threshold(blurred, thresh, 255, cv2.THRESH_BINARY_INV)
        quads = _quads_from_binary(binary)
        if quads:
            break
    if scale != 1.0:
        quads = [quad / scale for quad in quads]
    tol = max(2.0, 0.004 * min(height, width))
    kept = [quad.astype(np.float32) for quad in quads if not _touches_edge(quad, width, height, tol)]
    kept.sort(key=_quad_area, reverse=True)
    return kept[:4]


def _quads_from_binary(binary: np.ndarray) -> list[np.ndarray]:
    # RETR_LIST keeps a locator that sits inside a black letterbox. RETR_EXTERNAL
    # would return only the letterbox and hide the rectangle in its hole.
    contours, _hierarchy = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    height, width = binary.shape[:2]
    image_area = float(height * width)
    quads: list[np.ndarray] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < image_area * 0.04 or area > image_area * 0.96:
            continue
        peri = cv2.arcLength(contour, True)
        approx = None
        for fraction in (0.012, 0.02, 0.04, 0.07):
            candidate = cv2.approxPolyDP(contour, max(1.0, fraction * peri), True)
            if len(candidate) == 4 and cv2.isContourConvex(candidate):
                approx = candidate
                break
        if approx is None:
            x, y, rect_w, rect_h = cv2.boundingRect(contour)
            if rect_w < 24 or rect_h < 24:
                continue
            approx = np.array([[[x, y]], [[x + rect_w, y]], [[x + rect_w, y + rect_h]], [[x, y]]])
        quads.append(_order_quad(approx))
    return quads


def _order_quad(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), np.float32)
    total = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(total)]
    ordered[2] = pts[np.argmax(total)]
    diff = np.diff(pts, axis=1).ravel()
    ordered[1] = pts[np.argmin(diff)]
    ordered[3] = pts[np.argmax(diff)]
    return ordered


def _touches_edge(quad: np.ndarray, width: int, height: int, tol: float) -> bool:
    return bool(
        np.any(quad[:, 0] <= tol)
        or np.any(quad[:, 1] <= tol)
        or np.any(quad[:, 0] >= width - 1 - tol)
        or np.any(quad[:, 1] >= height - 1 - tol)
    )


def _quad_area(quad: np.ndarray) -> float:
    x = quad[:, 0]
    y = quad[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _warp(gray: np.ndarray, quad: np.ndarray, profile: Profile) -> tuple[np.ndarray, int, int, int]:
    inner_cols, inner_rows = warped_cells(profile)
    out_w = inner_cols * SAMPLE
    out_h = inner_rows * SAMPLE
    pad = SAMPLE
    dest = np.float32(
        [
            [pad, pad],
            [pad + out_w - 1, pad],
            [pad + out_w - 1, pad + out_h - 1],
            [pad, pad + out_h - 1],
        ]
    )
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), dest)
    border_value = 255 if gray.ndim == 2 else (255, 255, 255)
    canvas = cv2.warpPerspective(
        gray,
        matrix,
        (out_w + 2 * pad, out_h + 2 * pad),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
    return canvas, out_w, out_h, pad


def _sample(crop: np.ndarray, profile: Profile) -> np.ndarray | None:
    inner_cols, inner_rows = warped_cells(profile)
    cell = SAMPLE
    need_h = inner_rows * cell
    need_w = inner_cols * cell
    if crop.shape[0] < need_h or crop.shape[1] < need_w or crop.ndim != 3:
        return None
    image = crop[:need_h, :need_w]
    blocks = image.reshape(inner_rows, cell, inner_cols, cell, 3).swapaxes(1, 2)
    margin = max(2, (cell * 3) // 10)
    centers = blocks[:, :, margin : cell - margin, margin : cell - margin, :]
    return np.median(centers, axis=(2, 3))


def _color_grids(
    frame: np.ndarray,
    profile: Profile,
    dictionary: np.ndarray | None = None,
) -> list[np.ndarray]:
    quads = _candidate_quads(to_gray(frame))
    found: list[tuple[float, float, float, np.ndarray]] = []
    for quad in quads[:3]:
        try:
            warped, out_w, out_h, pad = _warp(frame, quad, profile)
        except cv2.error:
            continue
        for oy in _SHIFTS:
            for ox in _SHIFTS:
                y = pad + oy
                x = pad + ox
                if y < 0 or x < 0 or y + out_h > warped.shape[0] or x + out_w > warped.shape[1]:
                    continue
                samples = _sample(warped[y : y + out_h, x : x + out_w], profile)
                if samples is None:
                    continue
                for turned in (samples, np.rot90(samples, 2)):
                    measured = _content_colors(turned, profile)
                    if measured is None:
                        continue
                    score, grid, border, quiet = measured
                    confidence = _alignment_confidence(grid, dictionary)
                    found.append((confidence, score, -abs(ox) - abs(oy), grid, border, quiet))
    found.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [(grid, border, quiet) for _confidence, _score, _shift, grid, border, quiet in found[:6]]


def _alignment_confidence(grid: np.ndarray, dictionary: np.ndarray | None) -> float:
    """Prefer the shift whose cells sit clearly on one learned color.

    Border contrast is almost the same for a one-pixel miss, and that miss
    reads the neighboring symbol. The dictionary gap is what moves.
    """
    if dictionary is None:
        return 0.0
    _symbols, ambiguous = _classify(grid, dictionary)
    return 1.0 - float(np.mean(ambiguous))


def _content_colors(
    samples: np.ndarray, profile: Profile
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
    """Slice out the symbol grid. Separation is relative to this frame, not a fixed level."""
    rows, cols = symbol_shape(profile)
    border_mask, quiet_mask, notch_mask = grid_masks(cols, rows)
    if samples.shape[:2] != border_mask.shape or samples.ndim != 3:
        return None
    border = np.median(samples[border_mask], axis=0)
    quiet = np.median(samples[quiet_mask], axis=0)
    notch = np.median(samples[notch_mask], axis=0)
    border_pixels = samples[border_mask]
    spread = float(np.median(np.linalg.norm(border_pixels - border, axis=1)))
    separation = float(np.linalg.norm(border - quiet))
    if separation < max(spread * 4.0, 1.0):
        return None
    notch_matches_quiet = float(np.linalg.norm(notch - quiet)) < float(np.linalg.norm(notch - border))
    origin = BORDER + INNER_QUIET
    grid = samples[origin : origin + rows, origin : origin + cols]
    if grid.shape[:2] != (rows, cols):
        return None
    score = separation if notch_matches_quiet else separation * 0.15
    return score, grid, border, quiet


def _spatial_spread(block: np.ndarray, color: np.ndarray) -> float:
    pixels = block.reshape(-1, 3).astype(np.float32)
    if pixels.size == 0:
        return 0.0
    return float(np.median(np.linalg.norm(pixels - color, axis=1)))


def _band_core(block: np.ndarray) -> np.ndarray:
    """Drop the mixed cells on a swatch boundary and keep the flat middle."""
    width = block.shape[1]
    margin = max(1, width // 5)
    if width - 2 * margin >= 1:
        return block[:, margin : width - margin]
    return block


def _read_palette(
    grid: np.ndarray, border: np.ndarray, quiet: np.ndarray
) -> tuple[np.ndarray, int] | None:
    bits = _read_bit_count(grid[0], border, quiet)
    if bits is None or grid.shape[0] < 3:
        return None
    book = _dictionary_from_swatches(grid[1:], color_count(bits))
    if book is None:
        return None
    return book, bits


def _read_bit_count(row: np.ndarray, border: np.ndarray, quiet: np.ndarray) -> int | None:
    """Bit count from the top row. Closeness is to this frame's border and quiet colors."""
    if row.shape[0] < bits_row_width():
        return None
    pixels = row.astype(np.float32)
    toward_border = np.linalg.norm(pixels - border, axis=-1)
    toward_quiet = np.linalg.norm(pixels - quiet, axis=-1)
    ambiguous = np.minimum(toward_border, toward_quiet) > (0.72 * np.maximum(toward_border, toward_quiet))
    labels = (toward_quiet < toward_border).astype(np.uint8)
    agreed: list[int] = []
    for index in range(12):
        votes = [
            int(labels[copy * 12 + index])
            for copy in range(3)
            if not ambiguous[copy * 12 + index]
        ]
        if votes.count(0) < 2 and votes.count(1) < 2:
            return None
        agreed.append(0 if votes.count(0) >= 2 else 1)
    tail = labels[bits_row_width() :]
    tail_clear = ~ambiguous[bits_row_width() :]
    if tail.size:
        expected = np.arange(bits_row_width(), labels.size) % 2
        if int(tail_clear.sum()) < max(1, tail.size // 2):
            return None
        if float(np.mean(tail[tail_clear] == expected[tail_clear])) < 0.75:
            return None
    return decode_bits_value(agreed)


def _dictionary_from_swatches(grid: np.ndarray, symbols: int) -> np.ndarray | None:
    height, width = grid.shape[:2]
    mid = height // 2
    if mid < 1 or height - mid < 1 or width < symbols:
        return None
    edges = np.linspace(0, width, symbols + 1).astype(int)
    top_colors = []
    bottom_colors = []
    spreads: list[float] = []
    for index in range(symbols):
        if edges[index + 1] <= edges[index]:
            return None
        top = _band_core(grid[:mid, edges[index] : edges[index + 1]])
        bottom = _band_core(grid[mid:, edges[index] : edges[index + 1]])
        if top.size == 0 or bottom.size == 0:
            return None
        top_color = np.median(top, axis=(0, 1))
        bottom_color = np.median(bottom, axis=(0, 1))
        top_colors.append(top_color)
        bottom_colors.append(bottom_color)
        spreads.append(_spatial_spread(top, top_color))
        spreads.append(_spatial_spread(bottom, bottom_color))
    top_book = np.stack(top_colors)
    bottom_book = np.stack(bottom_colors)
    book = ((top_book + bottom_book) / 2.0).astype(np.float32)
    half_error = float(np.max(np.linalg.norm(top_book - bottom_book, axis=1)))
    separation = _min_separation(book)
    if separation <= 1.0:
        return None
    if half_error > 0.40 * separation or max(spreads) > 0.35 * separation:
        return None
    return book


def _min_separation(book: np.ndarray) -> float:
    farthest = 0.0
    nearest = float('inf')
    for i in range(len(book)):
        for j in range(i + 1, len(book)):
            distance = float(np.linalg.norm(book[i] - book[j]))
            farthest = max(farthest, distance)
            nearest = min(nearest, distance)
    if farthest <= 0:
        return 0.0
    return nearest


def _packet_from_colors(grid: np.ndarray, profile: Profile, dictionary: np.ndarray) -> Packet | None:
    symbols, ambiguous = _classify(grid, dictionary)
    if float(np.mean(ambiguous)) > 0.12:
        return None
    count = len(dictionary)
    if count != color_count(profile.bits):
        return None
    visual = decode_position(symbols[0, 1:], count)
    if visual is None:
        return None
    beacon = symbols[1:, 0]
    expected = column_beacon(profile.rows, count)
    if beacon.shape != expected.shape or float(np.mean(beacon == expected)) < 0.85:
        return None
    packet = packet_from_symbols(symbols[1:, 1:], profile)
    if packet is None or packet.seq != visual:
        return None
    return packet


def _classify(grid: np.ndarray, dictionary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = grid.astype(np.float32)[:, :, None, :] - dictionary[None, None, :, :]
    distance = np.sqrt(np.sum(diff * diff, axis=-1))
    best = np.argmin(distance, axis=-1)
    best_distance = np.take_along_axis(distance, best[:, :, None], axis=-1)[:, :, 0]
    masked = distance.copy()
    np.put_along_axis(masked, best[:, :, None], np.inf, axis=-1)
    second_distance = masked.min(axis=-1)
    # A cell is kept when its nearest dictionary color is clearly nearer than the next.
    ambiguous = best_distance > (0.72 * second_distance)
    return best.astype(np.uint8), ambiguous

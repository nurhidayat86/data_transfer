"""Frame layout for a video that is re-recorded by a capture card.

Each data cell is one of 2, 4, 8, 16, or 32 colors. The sender chooses
how many bits that is. The first frames (and a repeat at the end) show those
colors as flat swatches, and the top row of each swatch frame states the bit
count using only the border color and the quiet color. The receiver reads
that count, samples the swatches, and uses the observed list as its
dictionary.

Every data frame also carries its packet number three times, plus a column
beacon. A torn or missing position is how the receiver sees that data did not
survive the capture.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from reedsolo import RSCodec, ReedSolomonError

from opticast.errors import OpticastError

MAGIC = 0xA5
VERSION = 1
PREFIX = 16

KIND_CARD = 0
KIND_HEADER = 1
KIND_DATA = 2
KIND_PARITY = 3
KIND_PALETTE = 4

# The sender paints PALETTE in render.py. The receiver never reads that table.
# It reads the bit count from the swatch frame, then the colors under it.
DEFAULT_BITS = 4
MIN_BITS = 1
MAX_BITS = 5
SEQ_DIGITS = 8
SEQ_COPIES = 3
_BITS_SYNC = (1, 0, 1, 0)
_BITS_SPAN = 12
_BITS_COPIES = 3


def position_width() -> int:
    return SEQ_DIGITS * SEQ_COPIES + 1


def bits_row_width() -> int:
    return _BITS_SPAN * _BITS_COPIES


def color_count(bits: int) -> int:
    return 1 << bits


def widest_bits(cols: int) -> int:
    """Largest bit depth whose swatches fit on a grid of this many payload columns."""
    best = 0
    width = cols + 1
    for bits in range(MIN_BITS, MAX_BITS + 1):
        if width >= bits_row_width() and width >= color_count(bits) * 2:
            best = bits
    return best

MODE_SEAL = 1
MODE_PASSWORD = 2

# Cells around the data grid. The quiet margin is the light locator color and
# the border is the dark one, so a black letterbox does not swallow the frame.
# Symbol colors are not read from these two levels.
QUIET = 3
BORDER = 3
INNER_QUIET = 2
MARGIN = QUIET + BORDER + INNER_QUIET
NOTCH_W = 8
MODULE_FILL = 0.86

MANIFEST_VERSION = 1


@dataclass(frozen=True)
class Profile:
    """One density / robustness tradeoff. The logical grid is what the decoder locks to."""

    name: str
    cols: int
    rows: int
    block_data: int
    nsym: int
    fps: int
    repeat: int
    group_size: int
    cell_px: int
    canvas: tuple[int, int]
    bits: int = DEFAULT_BITS

    def __post_init__(self) -> None:
        if not MIN_BITS <= self.bits <= MAX_BITS:
            raise ValueError(f'{self.name}: bits per cell must be from {MIN_BITS} to {MAX_BITS}')
        if self.cols + 1 < bits_row_width() or self.cols + 1 < color_count(self.bits) * 2:
            raise ValueError(
                f'{self.name}: {color_count(self.bits)} colors do not fit. '
                f'This grid can carry {widest_bits(self.cols)} bits.'
            )
        bits = self.cols * self.rows * self.bits
        if bits % 8:
            raise ValueError(f'{self.name}: grid is not a whole number of bytes')
        if self.cols < position_width():
            raise ValueError(f'{self.name}: grid is too narrow for the position track')
        code = self.block_data + self.nsym
        if self.grid_bytes % code:
            raise ValueError(f'{self.name}: {self.grid_bytes} bytes is not divisible by {code}')
        if self.block_data <= PREFIX:
            raise ValueError(f'{self.name}: block is smaller than the frame header')
        if self.block_data + self.nsym > 255:
            raise ValueError(f'{self.name}: Reed-Solomon codeword exceeds 255 bytes')
        width, height = self.canvas
        if width % 2 or height % 2:
            raise ValueError(f'{self.name}: canvas dimensions must be even')
        need_w = (self.cols + 1 + 2 * MARGIN) * self.cell_px
        need_h = (self.rows + 1 + 2 * MARGIN) * self.cell_px
        if need_w > width or need_h > height:
            raise ValueError(f'{self.name}: pattern does not fit the canvas')

    @property
    def grid_bytes(self) -> int:
        return self.cols * self.rows * self.bits // 8

    @property
    def blocks(self) -> int:
        return self.grid_bytes // (self.block_data + self.nsym)

    @property
    def systematic(self) -> int:
        return self.blocks * self.block_data

    @property
    def payload(self) -> int:
        return self.systematic - PREFIX


def _profile(**kwargs: object) -> Profile:
    return Profile(**kwargs)  # type: ignore[arg-type]


# Column counts fill a 1920-wide canvas. A full-screen recording keeps the
# quiet ring, so the extra side pixels are data columns instead of empty margin.
# 102 and 168 are the widest counts that still divide the Reed-Solomon block.
PROFILES: dict[str, Profile] = {
    'robust': _profile(
        name='robust',
        cols=102,
        rows=48,
        block_data=32,
        nsym=16,
        fps=8,
        repeat=3,
        group_size=8,
        cell_px=16,
        canvas=(1920, 1080),
    ),
    'fast': _profile(
        name='fast',
        cols=168,
        rows=80,
        block_data=52,
        nsym=12,
        fps=12,
        repeat=2,
        group_size=8,
        cell_px=10,
        canvas=(1920, 1080),
    ),
    # Small logical payload, full-HD canvas, used to exercise a real downscale.
    'test': _profile(
        name='test',
        cols=40,
        rows=32,
        block_data=32,
        nsym=8,
        fps=8,
        repeat=2,
        group_size=4,
        cell_px=16,
        canvas=(1920, 1080),
    ),
}

PUBLIC_PROFILES = ('robust', 'fast')


@dataclass(frozen=True)
class Packet:
    kind: int
    seq: int
    body: bytes
    profile_name: str


@dataclass(frozen=True)
class Manifest:
    mode: int
    compressed: bool
    filename: str
    plain_sha256: bytes
    cipher_sha256: bytes
    cipher_len: int
    data_packets: int
    group_size: int
    payload_size: int
    cols: int
    rows: int
    nsym: int
    block_data: int
    blocks: int
    repeat: int
    bits: int
    eph_pub: bytes
    nonce: bytes
    salt: bytes
    sender_name: str
    sender_ed: bytes
    receiver_x: bytes
    sig: bytes


@lru_cache
def _codec(nsym: int) -> RSCodec:
    return RSCodec(nsym)


def symbol_shape(profile: Profile) -> tuple[int, int]:
    """(rows, cols) of the painted grid, including the position track."""
    return profile.rows + 1, profile.cols + 1


def warped_cells(profile: Profile) -> tuple[int, int]:
    """(cols, rows) inside the outer edge of the locator border."""
    pad = BORDER + INNER_QUIET
    rows, cols = symbol_shape(profile)
    return cols + 2 * pad, rows + 2 * pad


def pattern_cells(profile: Profile) -> tuple[int, int]:
    rows, cols = symbol_shape(profile)
    return cols + 2 * MARGIN, rows + 2 * MARGIN


@lru_cache
def grid_masks(cols: int, rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean masks for the locator border, the quiet ring, and the notch."""
    pad = BORDER + INNER_QUIET
    ic = cols + 2 * pad
    ir = rows + 2 * pad
    black = np.zeros((ir, ic), dtype=bool)
    black[:BORDER, :] = True
    black[-BORDER:, :] = True
    black[:, :BORDER] = True
    black[:, -BORDER:] = True
    notch_w = min(NOTCH_W, max(2, ic - 2 * BORDER))
    c0 = (ic - notch_w) // 2
    notch = np.zeros((ir, ic), dtype=bool)
    notch[1:BORDER, c0 : c0 + notch_w] = True
    black[notch] = False
    white = np.zeros((ir, ic), dtype=bool)
    white[BORDER : ir - BORDER, BORDER : ic - BORDER] = True
    white[pad : pad + rows, pad : pad + cols] = False
    return black, white, notch


def protect(systematic: bytes, profile: Profile) -> bytes:
    if len(systematic) != profile.systematic:
        raise OpticastError('internal: systematic block has the wrong length')
    rsc = _codec(profile.nsym)
    out = bytearray()
    step = profile.block_data
    for offset in range(0, len(systematic), step):
        out += rsc.encode(bytes(systematic[offset : offset + step]))
    if len(out) != profile.grid_bytes:
        raise OpticastError('internal: protected frame has the wrong length')
    return bytes(out)


def unprotect(grid: bytes, profile: Profile) -> bytes | None:
    if len(grid) != profile.grid_bytes:
        return None
    rsc = _codec(profile.nsym)
    step = profile.block_data + profile.nsym
    parts: list[bytes] = []
    try:
        for offset in range(0, len(grid), step):
            decoded = rsc.decode(bytearray(grid[offset : offset + step]))[0]
            parts.append(bytes(decoded))
    except ReedSolomonError:
        return None
    return b''.join(parts)


def stamp_crc(buf: bytearray) -> bytes:
    buf[12:16] = b'\x00\x00\x00\x00'
    struct.pack_into('>I', buf, 12, zlib.crc32(buf) & 0xFFFFFFFF)
    return bytes(buf)


def crc_ok(data: bytes) -> bool:
    buf = bytearray(data)
    (got,) = struct.unpack_from('>I', buf, 12)
    buf[12:16] = b'\x00\x00\x00\x00'
    return (zlib.crc32(buf) & 0xFFFFFFFF) == got


def build_frame(kind: int, seq: int, body: bytes, profile: Profile) -> bytes:
    if len(body) > profile.payload:
        raise OpticastError('packet does not fit in one video frame')
    buf = bytearray(profile.systematic)
    buf[0] = MAGIC
    buf[1] = VERSION
    buf[2] = kind
    struct.pack_into('>I', buf, 4, seq)
    struct.pack_into('>H', buf, 8, len(body))
    buf[PREFIX : PREFIX + len(body)] = body
    return stamp_crc(buf)


def parse_frame(systematic: bytes, profile: Profile) -> Packet | None:
    if len(systematic) != profile.systematic:
        return None
    if systematic[0] != MAGIC or systematic[1] != VERSION:
        return None
    if not crc_ok(systematic):
        return None
    kind = systematic[2]
    if kind not in (KIND_HEADER, KIND_DATA, KIND_PARITY):
        return None
    (seq,) = struct.unpack_from('>I', systematic, 4)
    (body_len,) = struct.unpack_from('>H', systematic, 8)
    if body_len > profile.payload or seq > 10_000_000:
        return None
    body = bytes(systematic[PREFIX : PREFIX + body_len])
    return Packet(kind=kind, seq=seq, body=body, profile_name=profile.name)


def bytes_to_symbols(data: bytes, profile: Profile) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    needed = profile.rows * profile.cols * profile.bits
    if bits.size < needed:
        raise OpticastError('internal: symbol grid is short')
    grouped = bits[:needed].reshape(-1, profile.bits)
    weights = 2 ** np.arange(profile.bits - 1, -1, -1)
    symbols = grouped @ weights
    return symbols.astype(np.uint8).reshape(profile.rows, profile.cols)


def symbols_to_bytes(symbols: np.ndarray, bits_per_cell: int) -> bytes:
    flat = np.ascontiguousarray(symbols, dtype=np.uint16).ravel()
    shifts = np.arange(bits_per_cell - 1, -1, -1)
    bits = ((flat[:, None] >> shifts) & 1).astype(np.uint8)
    return np.packbits(bits.ravel()).tobytes()


def packet_from_symbols(symbols: np.ndarray, profile: Profile) -> Packet | None:
    if symbols.shape != (profile.rows, profile.cols):
        return None
    raw = symbols_to_bytes(symbols, profile.bits)
    if len(raw) < profile.grid_bytes:
        return None
    systematic = unprotect(raw[: profile.grid_bytes], profile)
    if systematic is None:
        return None
    return parse_frame(systematic, profile)


def encode_position(seq: int, cols: int, symbols: int) -> np.ndarray:
    """Packet number written three times, then a checksum and a ramp.

    The ramp is positional filler: if the grid is shifted, the ramp no longer
    lands on the expected cells and the frame is rejected instead of being
    read as someone else's packet.
    """
    if cols < position_width():
        raise OpticastError('profile is too narrow for the position track')
    digits: list[int] = []
    value = seq
    for _ in range(SEQ_DIGITS):
        digits.append(value % symbols)
        value //= symbols
    digits.reverse()
    row = np.zeros(cols, np.uint8)
    for copy in range(SEQ_COPIES):
        start = copy * SEQ_DIGITS
        row[start : start + SEQ_DIGITS] = digits
    row[SEQ_COPIES * SEQ_DIGITS] = sum(digits) % symbols
    start = position_width()
    row[start:] = np.arange(start, cols) % symbols
    return row


def decode_position(row: np.ndarray, symbols: int) -> int | None:
    row = np.asarray(row)
    if row.size < position_width():
        return None
    copies = [row[copy * SEQ_DIGITS : (copy + 1) * SEQ_DIGITS] for copy in range(SEQ_COPIES)]
    digits: list[int] = []
    for index in range(SEQ_DIGITS):
        votes = [int(copy[index]) for copy in copies]
        winner = next((vote for vote in votes if votes.count(vote) >= 2), None)
        if winner is None:
            return None
        digits.append(winner)
    if int(row[SEQ_COPIES * SEQ_DIGITS]) != sum(digits) % symbols:
        return None
    start = position_width()
    tail = row[start:]
    if tail.size:
        expected = np.arange(start, row.size) % symbols
        if float(np.mean(tail == expected)) < 0.75:
            return None
    seq = 0
    for digit in digits:
        seq = seq * symbols + digit
    return seq


def column_beacon(rows: int, symbols: int) -> np.ndarray:
    return (np.arange(rows) % symbols).astype(np.uint8)


def encode_bits_row(bits: int, cols: int) -> np.ndarray:
    """Bit count, written three times with only the two locator colors.

    Color 0 is the border and color 1 is the quiet margin. A receiver that has
    not learned the palette can still read this row by which of those two
    measured colors each cell is closer to.
    """
    if not MIN_BITS <= bits <= MAX_BITS:
        raise OpticastError(f'bits per cell must be from {MIN_BITS} to {MAX_BITS}')
    if cols < bits_row_width():
        raise OpticastError('grid is too narrow for the color-count row')
    value = [(bits >> shift) & 1 for shift in (3, 2, 1, 0)]
    check = [1 - bit for bit in value]
    copy = [*_BITS_SYNC, *value, *check]
    row = np.zeros(cols, np.uint8)
    for copy_index in range(_BITS_COPIES):
        start = copy_index * _BITS_SPAN
        row[start : start + _BITS_SPAN] = copy
    start = bits_row_width()
    row[start:] = np.arange(start, cols) % 2
    return row


def decode_bits_value(cells: list[int] | np.ndarray) -> int | None:
    """Read a bit count from one majority-voted copy: sync, 4 bits, inverted check."""
    cells = [int(cell) for cell in cells]
    if len(cells) != _BITS_SPAN or cells[:4] != list(_BITS_SYNC):
        return None
    value = cells[4:8]
    check = cells[8:12]
    if check != [1 - bit for bit in value]:
        return None
    bits = 0
    for bit in value:
        bits = (bits << 1) | bit
    if not MIN_BITS <= bits <= MAX_BITS:
        return None
    return bits


class _Cursor:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.i = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.i + n > len(self.data):
            raise OpticastError('The transfer header is truncated.')
        chunk = self.data[self.i : self.i + n]
        self.i += n
        return chunk

    def unpack(self, fmt: str) -> tuple[int, ...]:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))

    def text(self) -> str:
        (n,) = self.unpack('>H')
        if n > 400:
            raise OpticastError('The transfer header has an invalid name.')
        raw = self.take(n)
        try:
            return raw.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise OpticastError('The transfer header has an invalid name.') from exc


def _pack_text(text: str) -> bytes:
    raw = text.encode('utf-8')
    if len(raw) > 400:
        raise OpticastError('A name in the transfer is too long.')
    return struct.pack('>H', len(raw)) + raw


def pack_unsigned(manifest: Manifest) -> bytes:
    return b''.join(
        [
            struct.pack('>BBB', MANIFEST_VERSION, manifest.mode, int(manifest.compressed)),
            _pack_text(manifest.filename),
            manifest.plain_sha256,
            manifest.cipher_sha256,
            struct.pack(
                '>QIHHHHHHHHB',
                manifest.cipher_len,
                manifest.data_packets,
                manifest.group_size,
                manifest.payload_size,
                manifest.cols,
                manifest.rows,
                manifest.nsym,
                manifest.block_data,
                manifest.blocks,
                manifest.repeat,
                manifest.bits,
            ),
            manifest.eph_pub,
            manifest.nonce,
            manifest.salt,
            _pack_text(manifest.sender_name),
            manifest.sender_ed,
            manifest.receiver_x,
        ]
    )


def pack_manifest(manifest: Manifest) -> bytes:
    if len(manifest.sig) != 64:
        raise OpticastError('internal: signature length')
    return pack_unsigned(manifest) + manifest.sig


def unpack_manifest(blob: bytes) -> tuple[Manifest, bytes]:
    if len(blob) < 64:
        raise OpticastError('The transfer header is truncated.')
    unsigned, sig = blob[:-64], blob[-64:]
    cur = _Cursor(unsigned)
    version, mode, compressed = cur.unpack('>BBB')
    if version != MANIFEST_VERSION:
        raise OpticastError(f'This video uses Opticast header version {version}, which this program cannot read.')
    if mode not in (MODE_SEAL, MODE_PASSWORD):
        raise OpticastError('The transfer header has an unknown encryption mode.')
    filename = cur.text()
    plain_sha = cur.take(32)
    cipher_sha = cur.take(32)
    numbers = cur.unpack('>QIHHHHHHHHB')
    if not MIN_BITS <= numbers[10] <= MAX_BITS:
        raise OpticastError('The transfer header has an unknown color depth.')
    eph = cur.take(32)
    nonce = cur.take(12)
    salt = cur.take(16)
    sender_name = cur.text()
    sender_ed = cur.take(32)
    receiver_x = cur.take(32)
    if cur.i != len(unsigned):
        raise OpticastError('The transfer header has trailing bytes.')
    manifest = Manifest(
        mode=mode,
        compressed=bool(compressed),
        filename=filename,
        plain_sha256=plain_sha,
        cipher_sha256=cipher_sha,
        cipher_len=numbers[0],
        data_packets=numbers[1],
        group_size=numbers[2],
        payload_size=numbers[3],
        cols=numbers[4],
        rows=numbers[5],
        nsym=numbers[6],
        block_data=numbers[7],
        blocks=numbers[8],
        repeat=numbers[9],
        bits=numbers[10],
        eph_pub=eph,
        nonce=nonce,
        salt=salt,
        sender_name=sender_name,
        sender_ed=sender_ed,
        receiver_x=receiver_x,
        sig=sig,
    )
    return manifest, unsigned


def split_header(blob: bytes, payload: int) -> list[bytes]:
    overhead = 8
    if payload <= overhead:
        raise OpticastError('profile payload is too small for a header')
    room = payload - overhead
    count = max(1, (len(blob) + room - 1) // room)
    chunks = []
    for index in range(count):
        piece = blob[index * room : (index + 1) * room]
        chunks.append(struct.pack('>HHI', index, count, len(blob)) + piece)
    return chunks


def assemble_header(chunks: dict[int, bytes]) -> bytes | None:
    if 0 not in chunks or len(chunks[0]) < 8:
        return None
    index, count, total = struct.unpack('>HHI', chunks[0][:8])
    if index != 0 or count <= 0 or count > 10_000 or total <= 0 or total > 1_000_000:
        return None
    if any(i not in chunks for i in range(count)):
        return None
    parts: list[bytes] = []
    for i in range(count):
        body = chunks[i]
        if len(body) < 8:
            return None
        idx, cnt, tot = struct.unpack('>HHI', body[:8])
        if idx != i or cnt != count or tot != total:
            return None
        parts.append(body[8:])
    blob = b''.join(parts)
    if len(blob) < total:
        return None
    return blob[:total]


def make_aad(mode: int, receiver_x: bytes, sender_ed: bytes, plain_sha: bytes, filename: str) -> bytes:
    name = filename.encode('utf-8')
    if mode == MODE_SEAL:
        return b'opticast-v1\0' + receiver_x + sender_ed + plain_sha + name
    if mode == MODE_PASSWORD:
        return b'opticast-v1-pw\0' + plain_sha + name
    raise OpticastError('unsupported encryption mode')

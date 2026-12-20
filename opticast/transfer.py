"""Seal a file and carry it as a video, then open that video back into the file."""

from __future__ import annotations

import hashlib
import os
import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from opticast.errors import OpticastError
from opticast.identity import (
    Identity,
    Peer,
    decrypt,
    encrypt,
    open_key,
    password_key,
    seal_key,
)
from opticast.protocol import (
    KIND_DATA,
    KIND_HEADER,
    KIND_PALETTE,
    KIND_PARITY,
    MAX_BITS,
    MIN_BITS,
    MODE_PASSWORD,
    MODE_SEAL,
    Manifest,
    Packet,
    Profile,
    PROFILES,
    color_count,
    widest_bits,
    PUBLIC_PROFILES,
    assemble_header,
    make_aad,
    pack_manifest,
    pack_unsigned,
    split_header,
    unpack_manifest,
)
from opticast.render import extract_packet, observe_palette, render_card, render_packet, render_palette
from opticast.video import iter_video_frames, write_video

_FILENAME = re.compile(r'[^A-Za-z0-9._ -]+')


@dataclass(frozen=True)
class Transfer:
    profile: Profile
    manifest: Manifest
    header_chunks: list[bytes]
    data_packets: list[bytes]
    parity_packets: list[bytes]
    plaintext_len: int


@dataclass
class DecryptReport:
    filename: str
    plaintext: bytes
    frames_seen: int
    frames_locked: int
    packets: int
    repaired: int
    sender: str
    mode: str
    palette_frames: int = 0
    bits: int = 0


@dataclass
class ProbeReport:
    frames_seen: int
    frames_locked: int
    header_ok: bool
    filename: str
    data_found: int
    data_total: int
    missing: list[int]
    repaired: int
    note: str
    palette_frames: int = 0
    bits: int = 0


@dataclass
class _Assembler:
    profiles: tuple[Profile, ...]
    profile: Profile | None = None
    frames_seen: int = 0
    frames_locked: int = 0
    palette_frames: int = 0
    dictionary: np.ndarray | None = None
    votes: dict[tuple[int, int], dict[bytes, int]] = field(default_factory=dict)

    def add(self, packet: Packet) -> None:
        bucket = self.votes.setdefault((packet.kind, packet.seq), {})
        bucket[packet.body] = bucket.get(packet.body, 0) + 1

    def body(self, kind: int, seq: int) -> bytes | None:
        bucket = self.votes.get((kind, seq))
        if not bucket:
            return None
        return max(bucket.items(), key=lambda item: item[1])[0]

    def bodies(self, kind: int) -> dict[int, bytes]:
        found: dict[int, bytes] = {}
        for (vote_kind, seq), bucket in self.votes.items():
            if vote_kind == kind and bucket:
                found[seq] = max(bucket.items(), key=lambda item: item[1])[0]
        return found


def sanitize_filename(name: str) -> str:
    base = Path(name).name.replace('\\', '/').split('/')[-1]
    base = _FILENAME.sub('_', base).strip(' .')
    if len(base) > 80:
        stem, dot, ext = base.rpartition('.')
        if dot and stem and len(ext) <= 8:
            base = stem[: 79 - len(ext)] + '.' + ext
        else:
            base = base[:80]
    return base or 'payload.bin'


def resolve_profile(
    name: str,
    fps: int | None = None,
    repeat: int | None = None,
    bits: int | None = None,
) -> Profile:
    if name not in PROFILES or name not in PUBLIC_PROFILES:
        known = ', '.join(PUBLIC_PROFILES)
        raise OpticastError(f'Unknown profile {name!r}. Choose one of: {known}.')
    profile = PROFILES[name]
    if bits is not None and not MIN_BITS <= bits <= MAX_BITS:
        raise OpticastError(f'Bits per cell must be from {MIN_BITS} to {MAX_BITS}.')
    if fps is not None and not 1 <= fps <= 30:
        raise OpticastError('Playback FPS must be from 1 to 30. The capture card should run faster than this.')
    if repeat is not None and not 1 <= repeat <= 8:
        raise OpticastError('Repeat must be from 1 to 8.')
    chosen_bits = profile.bits if bits is None else bits
    if profile.cols + 1 < color_count(chosen_bits) * 2:
        room = widest_bits(profile.cols)
        raise OpticastError(
            f'{profile.name} can carry {room} bits ({color_count(room)} colors). '
            f'{chosen_bits} bits is {color_count(chosen_bits)} colors and needs a wider grid.'
        )
    if fps is None and repeat is None and chosen_bits == profile.bits:
        return profile
    return replace(
        profile,
        fps=profile.fps if fps is None else fps,
        repeat=profile.repeat if repeat is None else repeat,
        bits=chosen_bits,
    )


def build_transfer(
    data: bytes,
    filename: str,
    profile: Profile,
    *,
    sender: Identity | None = None,
    peer: Peer | None = None,
    password: str | None = None,
) -> Transfer:
    if bool(password) == bool(peer):
        raise OpticastError('Choose a trusted receiver or a shared passphrase, not both.')
    if peer is not None and sender is None:
        raise OpticastError('Sealing for a receiver needs the sender identity.')
    safe_name = sanitize_filename(filename)
    compressed_body, compressed = _maybe_compress(data)
    plain_sha = hashlib.sha256(data).digest()
    nonce = os.urandom(12)
    salt = os.urandom(16)
    if peer is not None and sender is not None:
        mode = MODE_SEAL
        ephemeral = X25519PrivateKey.generate()
        eph_pub = ephemeral.public_key().public_bytes_raw()
        key = seal_key(ephemeral, peer.x25519, salt)
        sender_name = sender.name
        sender_ed = sender.ed25519_public
        receiver_x = peer.x25519
        aad = make_aad(mode, receiver_x, sender_ed, plain_sha, safe_name)
    else:
        assert password is not None
        mode = MODE_PASSWORD
        eph_pub = bytes(32)
        key = password_key(password, salt)
        sender_name = ''
        sender_ed = bytes(32)
        receiver_x = bytes(32)
        aad = make_aad(mode, receiver_x, sender_ed, plain_sha, safe_name)
    ciphertext = encrypt(key, nonce, compressed_body, aad)
    cipher_sha = hashlib.sha256(ciphertext).digest()
    packets = _split(ciphertext, profile.payload)
    manifest = Manifest(
        mode=mode,
        compressed=compressed,
        filename=safe_name,
        plain_sha256=plain_sha,
        cipher_sha256=cipher_sha,
        cipher_len=len(ciphertext),
        data_packets=len(packets),
        group_size=profile.group_size,
        payload_size=profile.payload,
        cols=profile.cols,
        rows=profile.rows,
        nsym=profile.nsym,
        block_data=profile.block_data,
        blocks=profile.blocks,
        repeat=profile.repeat,
        bits=profile.bits,
        eph_pub=eph_pub,
        nonce=nonce,
        salt=salt,
        sender_name=sender_name,
        sender_ed=sender_ed,
        receiver_x=receiver_x,
        sig=bytes(64),
    )
    unsigned = pack_unsigned(manifest)
    if mode == MODE_SEAL and sender is not None:
        signature = sender.ed25519_private.sign(unsigned)
    else:
        signature = bytes(64)
    manifest = replace(manifest, sig=signature)
    header = pack_manifest(manifest)
    return Transfer(
        profile=profile,
        manifest=manifest,
        header_chunks=split_header(header, profile.payload),
        data_packets=packets,
        parity_packets=_parity(packets, profile.group_size, profile.payload),
        plaintext_len=len(data),
    )


def _palette_hold(profile: Profile, *, trailer: bool) -> int:
    if trailer:
        return max(profile.repeat * 2, 4)
    return max(profile.fps, 6)


def frame_count(transfer: Transfer) -> int:
    profile = transfer.profile
    hold = _header_hold(profile, trailer=False)
    trailer = _header_hold(profile, trailer=True)
    return (
        profile.fps
        + _palette_hold(profile, trailer=False)
        + len(transfer.header_chunks) * hold
        + len(transfer.data_packets) * profile.repeat
        + len(transfer.parity_packets) * profile.repeat
        + len(transfer.header_chunks) * trailer
        + _palette_hold(profile, trailer=True)
        + profile.fps * 2
    )


def iter_units(transfer: Transfer) -> Iterator[tuple[np.ndarray, int, int, int]]:
    """Yield (image, hold_frames, kind, seq) for the file the sender plays full screen."""
    profile = transfer.profile
    yield render_card(profile, 'start'), profile.fps, 0, 0
    yield render_palette(profile), _palette_hold(profile, trailer=False), KIND_PALETTE, 0
    hold = _header_hold(profile, trailer=False)
    for index, chunk in enumerate(transfer.header_chunks):
        yield render_packet(KIND_HEADER, index, chunk, profile), hold, KIND_HEADER, index
    if profile.group_size <= 0:
        for index, packet in enumerate(transfer.data_packets):
            yield render_packet(KIND_DATA, index, packet, profile), profile.repeat, KIND_DATA, index
    else:
        group = profile.group_size
        for group_index, start in enumerate(range(0, len(transfer.data_packets), group)):
            for offset, packet in enumerate(transfer.data_packets[start : start + group]):
                seq = start + offset
                yield render_packet(KIND_DATA, seq, packet, profile), profile.repeat, KIND_DATA, seq
            yield (
                render_packet(KIND_PARITY, group_index, transfer.parity_packets[group_index], profile),
                profile.repeat,
                KIND_PARITY,
                group_index,
            )
    trailer = _header_hold(profile, trailer=True)
    for index, chunk in enumerate(transfer.header_chunks):
        yield render_packet(KIND_HEADER, index, chunk, profile), trailer, KIND_HEADER, index
    yield render_palette(profile), _palette_hold(profile, trailer=True), KIND_PALETTE, 1
    yield render_card(profile, 'end'), profile.fps * 2, 0, 1


def write_transfer_video(transfer: Transfer, path: Path) -> int:
    width, height = transfer.profile.canvas

    def frames() -> Iterator[np.ndarray]:
        for image, hold, _kind, _seq in iter_units(transfer):
            for _ in range(hold):
                yield image

    return write_video(path, frames(), (width, height), fps=transfer.profile.fps)


def decrypt_video(
    path: Path,
    *,
    identity: Identity | None = None,
    password: str | None = None,
    profiles: tuple[Profile, ...] | None = None,
) -> DecryptReport:
    chosen = profiles or _public_profiles()
    dictionary, learned, palette_frames = _learn(iter_video_frames(path), chosen)
    _require_dictionary(dictionary)
    assembler = _scan(iter_video_frames(path), chosen, dictionary, learned)
    assembler.palette_frames = palette_frames
    return _finish(assembler, identity=identity, password=password)


def decrypt_frames(
    frames: list[np.ndarray] | Iterator[np.ndarray],
    *,
    identity: Identity | None = None,
    password: str | None = None,
    profiles: tuple[Profile, ...] | None = None,
) -> DecryptReport:
    material = list(frames)
    chosen = profiles or _public_profiles()
    dictionary, learned, palette_frames = _learn(material, chosen)
    _require_dictionary(dictionary)
    assembler = _scan(material, chosen, dictionary, learned)
    assembler.palette_frames = palette_frames
    return _finish(assembler, identity=identity, password=password)


def probe_video(path: Path, profiles: tuple[Profile, ...] | None = None) -> ProbeReport:
    chosen = profiles or _public_profiles()
    dictionary, learned, palette_frames = _learn(iter_video_frames(path), chosen)
    if dictionary is None:
        seen = 0
        for _frame in iter_video_frames(path):
            seen += 1
        return ProbeReport(
            frames_seen=seen,
            frames_locked=0,
            header_ok=False,
            filename='',
            data_found=0,
            data_total=0,
            missing=[],
            repaired=0,
            palette_frames=0,
            bits=0,
            note=(
                'No color dictionary was found. Record from the opening color frames '
                'through the end card so the reader can learn the capture colors.'
            ),
        )
    assembler = _scan(iter_video_frames(path), chosen, dictionary, learned)
    assembler.palette_frames = palette_frames
    return _probe(assembler)


def _public_profiles() -> tuple[Profile, ...]:
    return tuple(PROFILES[name] for name in PUBLIC_PROFILES)


def _require_dictionary(dictionary: np.ndarray | None) -> None:
    if dictionary is None:
        raise OpticastError(
            'No color dictionary was found. Record from the opening color frames '
            'through the end card so the reader can learn the capture colors.'
        )


def _learn(
    frames: Iterator[np.ndarray] | list[np.ndarray],
    profiles: tuple[Profile, ...],
) -> tuple[np.ndarray | None, Profile | None, int]:
    books: list[np.ndarray] = []
    learned: Profile | None = None
    previous_sig: bytes | None = None
    for frame in frames:
        signature = _quick_sig(frame)
        if signature == previous_sig:
            continue
        previous_sig = signature
        search = (learned,) if learned is not None else profiles
        for profile in search:
            found = observe_palette(frame, profile)
            if found is None:
                continue
            book, bits = found
            if learned is not None and bits != learned.bits:
                continue
            try:
                candidate = replace(profile, bits=bits)
            except ValueError:
                continue
            books.append(book)
            learned = candidate
            break
    if not books or learned is None:
        return None, learned, 0
    return np.median(np.stack(books), axis=0).astype(np.float32), learned, len(books)


def _scan(
    frames: Iterator[np.ndarray] | list[np.ndarray],
    profiles: tuple[Profile, ...],
    dictionary: np.ndarray,
    learned: Profile | None = None,
) -> _Assembler:
    assembler = _Assembler(profiles=profiles, dictionary=dictionary, profile=learned)
    previous_sig: bytes | None = None
    previous_packet: Packet | None = None
    for frame in frames:
        assembler.frames_seen += 1
        signature = _quick_sig(frame)
        if signature == previous_sig:
            if previous_packet is not None:
                assembler.add(previous_packet)
                assembler.frames_locked += 1
            continue
        previous_sig = signature
        search = (assembler.profile,) if assembler.profile is not None else assembler.profiles
        packet = extract_packet(frame, search, dictionary)
        previous_packet = packet
        if packet is None:
            continue
        if assembler.profile is None:
            depth = int(round(np.log2(max(len(dictionary), 2))))
            assembler.profile = replace(PROFILES[packet.profile_name], bits=depth)
        elif packet.profile_name != assembler.profile.name:
            previous_packet = None
            continue
        assembler.add(packet)
        assembler.frames_locked += 1
    return assembler


def _finish(
    assembler: _Assembler,
    *,
    identity: Identity | None,
    password: str | None,
) -> DecryptReport:
    manifest, unsigned = _require_manifest(assembler)
    profile = assembler.profile
    assert profile is not None
    _check_profile(manifest, profile)
    repaired, payloads = _collect_payload(assembler, manifest)
    ciphertext = _join_payload(payloads, manifest)
    if hashlib.sha256(ciphertext).digest() != manifest.cipher_sha256:
        raise OpticastError(
            'The recording changed part of the file after the packets were assembled. '
            'Record the playback again, and keep the quiet margin inside the capture.'
        )
    aad = make_aad(
        manifest.mode,
        manifest.receiver_x,
        manifest.sender_ed,
        manifest.plain_sha256,
        manifest.filename,
    )
    if manifest.mode == MODE_SEAL:
        if identity is None:
            raise OpticastError('This video is sealed to a handshake key. Decrypt it with the receiver --identity.')
        _verify_sender(identity, manifest, unsigned)
        try:
            key = open_key(identity.x25519_private, manifest.eph_pub, manifest.salt)
            opened = decrypt(key, manifest.nonce, ciphertext, aad)
        except (InvalidTag, ValueError) as exc:
            raise OpticastError('Could not open this video with the receiver identity.') from exc
        sender = manifest.sender_name
        mode = 'handshake'
    elif manifest.mode == MODE_PASSWORD:
        if not password:
            raise OpticastError('This video was sealed with a shared passphrase. Pass --password to decrypt it.')
        try:
            key = password_key(password, manifest.salt)
            opened = decrypt(key, manifest.nonce, ciphertext, aad)
        except (InvalidTag, ValueError) as exc:
            raise OpticastError('The passphrase does not open this video.') from exc
        sender = ''
        mode = 'passphrase'
    else:
        raise OpticastError('The transfer header has an unknown encryption mode.')
    try:
        plain = zlib.decompress(opened) if manifest.compressed else opened
    except zlib.error as exc:
        raise OpticastError('The recovered bytes failed their integrity check.') from exc
    if hashlib.sha256(plain).digest() != manifest.plain_sha256:
        raise OpticastError('The recovered file failed its integrity check.')
    return DecryptReport(
        filename=sanitize_filename(manifest.filename),
        plaintext=plain,
        frames_seen=assembler.frames_seen,
        frames_locked=assembler.frames_locked,
        packets=manifest.data_packets,
        repaired=repaired,
        sender=sender,
        mode=mode,
        palette_frames=assembler.palette_frames,
        bits=profile.bits,
    )


def _probe(assembler: _Assembler) -> ProbeReport:
    if assembler.profile is None or not assembler.bodies(KIND_HEADER):
        return ProbeReport(
            frames_seen=assembler.frames_seen,
            frames_locked=assembler.frames_locked,
            header_ok=False,
            filename='',
            data_found=0,
            data_total=0,
            missing=[],
            repaired=0,
            note=(
                'No transfer frames locked. Play the video full screen, keep the quiet margin '
                'inside the capture, and record the opening color frames through the end card.'
            ),
            palette_frames=assembler.palette_frames,
            bits=0 if assembler.profile is None else assembler.profile.bits,
        )
    try:
        manifest, _unsigned = _require_manifest(assembler)
    except OpticastError as exc:
        return ProbeReport(
            frames_seen=assembler.frames_seen,
            frames_locked=assembler.frames_locked,
            header_ok=False,
            filename='',
            data_found=len(assembler.bodies(KIND_DATA)),
            data_total=0,
            missing=[],
            repaired=0,
            palette_frames=assembler.palette_frames,
            bits=0 if assembler.profile is None else assembler.profile.bits,
            note=str(exc),
        )
    repaired, payloads = _collect_payload(assembler, manifest)
    missing = [i for i in range(manifest.data_packets) if i not in payloads]
    if not missing:
        note = 'Every data packet is present. Decrypt should rebuild the file.'
    else:
        note = (
            f'{len(missing)} data packet(s) are still missing. The position track on each '
            'frame names the packet, so a gap here is data the capture skipped. Record the '
            'whole playback, including both color dictionaries and the end card.'
        )
    return ProbeReport(
        frames_seen=assembler.frames_seen,
        frames_locked=assembler.frames_locked,
        header_ok=True,
        filename=manifest.filename,
        data_found=manifest.data_packets - len(missing),
        data_total=manifest.data_packets,
        missing=missing,
        repaired=repaired,
        palette_frames=assembler.palette_frames,
        bits=manifest.bits,
        note=note,
    )


def _require_manifest(assembler: _Assembler) -> tuple[Manifest, bytes]:
    blob = assemble_header(assembler.bodies(KIND_HEADER))
    if blob is None:
        raise OpticastError(
            'The recording does not contain a complete transfer header. '
            'Start the capture before playback begins and stop it only after the end card.'
        )
    try:
        return unpack_manifest(blob)
    except OpticastError:
        raise
    except Exception as exc:
        raise OpticastError('The transfer header could not be read from the recording.') from exc


def _check_profile(manifest: Manifest, profile: Profile) -> None:
    expected = (
        profile.cols,
        profile.rows,
        profile.nsym,
        profile.block_data,
        profile.blocks,
        profile.payload,
        profile.bits,
    )
    got = (
        manifest.cols,
        manifest.rows,
        manifest.nsym,
        manifest.block_data,
        manifest.blocks,
        manifest.payload_size,
        manifest.bits,
    )
    if expected != got:
        raise OpticastError('The transfer header does not match the frames that were read.')
    if manifest.cipher_len <= 0 or manifest.data_packets <= 0 or manifest.data_packets > 2_000_000:
        raise OpticastError('The transfer header has an impossible length.')
    last = manifest.cipher_len - manifest.payload_size * (manifest.data_packets - 1)
    if last <= 0 or last > manifest.payload_size:
        raise OpticastError('The transfer header packet count does not match the encrypted length.')


def _verify_sender(identity: Identity, manifest: Manifest, unsigned: bytes) -> None:
    if manifest.receiver_x != identity.x25519_public:
        raise OpticastError(
            'This video was sealed for a different receiver. '
            'Decrypt it with the identity whose public card the sender imported.'
        )
    peer = identity.peer_by_ed25519(manifest.sender_ed)
    if peer is None:
        who = manifest.sender_name or 'unknown'
        raise OpticastError(
            f'The sender "{who}" is not in this identity\'s trust store. '
            'Finish the offline handshake: import the sender card with opticast handshake.'
        )
    try:
        Ed25519PublicKey.from_public_bytes(manifest.sender_ed).verify(manifest.sig, unsigned)
    except Exception as exc:
        raise OpticastError('The sender signature on this video is not valid.') from exc


def _collect_payload(assembler: _Assembler, manifest: Manifest) -> tuple[int, dict[int, bytes]]:
    data = dict(assembler.bodies(KIND_DATA))
    # Ignore sequence numbers outside the file. A decoded card cannot vote them in
    # over a repeated real packet, and a stray seq must not shift the join.
    data = {seq: body for seq, body in data.items() if 0 <= seq < manifest.data_packets}
    parity = {
        seq: body
        for seq, body in assembler.bodies(KIND_PARITY).items()
        if seq >= 0
    }
    repaired = _restore(data, parity, manifest)
    return repaired, data


def _restore(data: dict[int, bytes], parity: dict[int, bytes], manifest: Manifest) -> int:
    if manifest.group_size <= 0:
        return 0
    size = manifest.payload_size
    repaired = 0
    for group_index, start in enumerate(range(0, manifest.data_packets, manifest.group_size)):
        indexes = list(range(start, min(start + manifest.group_size, manifest.data_packets)))
        missing = [i for i in indexes if i not in data]
        if not missing or len(missing) > 1 or group_index not in parity:
            continue
        acc = bytearray(parity[group_index].ljust(size, b'\x00')[:size])
        for index in indexes:
            if index in missing:
                continue
            block = data[index].ljust(size, b'\x00')
            for pos in range(size):
                acc[pos] ^= block[pos]
        data[missing[0]] = bytes(acc)
        repaired += 1
    return repaired


def _join_payload(data: dict[int, bytes], manifest: Manifest) -> bytes:
    missing = [i for i in range(manifest.data_packets) if i not in data]
    if missing:
        shown = ', '.join(str(i) for i in missing[:12])
        extra = '' if len(missing) <= 12 else f' (+{len(missing) - 12} more)'
        raise OpticastError(
            f'{len(missing)} data packet(s) did not survive the capture and could not be repaired: '
            f'{shown}{extra}. Record the whole playback at a higher bitrate, or encrypt again with a higher --repeat.'
        )
    parts: list[bytes] = []
    remaining = manifest.cipher_len
    for index in range(manifest.data_packets):
        need = remaining if index == manifest.data_packets - 1 else manifest.payload_size
        raw = data[index]
        if len(raw) < need:
            raise OpticastError(f'Data packet {index} is shorter than the transfer header says it is.')
        parts.append(raw[:need])
        remaining -= need
    return b''.join(parts)


def _header_hold(profile: Profile, trailer: bool) -> int:
    if trailer:
        return max(profile.repeat * 2, 3)
    return max(profile.repeat * 3, profile.fps, 4)


def _maybe_compress(data: bytes) -> tuple[bytes, bool]:
    if len(data) < 32:
        return data, False
    compressed = zlib.compress(data, 9)
    if len(compressed) < len(data):
        return compressed, True
    return data, False


def _split(buf: bytes, size: int) -> list[bytes]:
    if size <= 0:
        raise OpticastError('internal: empty payload')
    return [buf[i : i + size] for i in range(0, len(buf), size)] or [b'']


def _parity(packets: list[bytes], group: int, size: int) -> list[bytes]:
    if group <= 0:
        return []
    out: list[bytes] = []
    for start in range(0, len(packets), group):
        acc = bytearray(size)
        for packet in packets[start : start + group]:
            padded = packet.ljust(size, b'\x00')
            for pos, value in enumerate(padded[:size]):
                acc[pos] ^= value
        out.append(bytes(acc))
    return out


def _quick_sig(frame: np.ndarray) -> bytes:
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    return small.tobytes()

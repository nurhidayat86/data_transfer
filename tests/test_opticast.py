"""Round-trips through a clean frame, a damaged frame, and an OBS-like recording."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opticast.cli import main
from opticast.errors import OpticastError
from opticast.identity import keygen, load_card, load_identity, trust_peer, write_card
from opticast.protocol import KIND_DATA, PROFILES, Profile, build_frame, protect, unprotect
from opticast.render import PALETTE, explain_frame, extract_packet, observe_palette, render_packet, render_palette
from opticast.simulate import DEFAULT_CAPTURE, degrade_image, simulate_units
from opticast.transfer import (
    build_transfer,
    decrypt_frames,
    decrypt_video,
    iter_units,
    probe_video,
    sanitize_filename,
    write_transfer_video,
)

PROFILE = PROFILES['test']
BODY = b'opticast frame survives capture'


def _save(path: Path, image: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(image).save(path)


def _dictionary(settings=None, *, turn: int = 0) -> np.ndarray:
    swatch = render_palette(PROFILE)
    if turn:
        swatch = np.rot90(swatch, turn)
    if settings is not None:
        swatch = degrade_image(swatch, settings)
    found = observe_palette(swatch, PROFILE)
    assert found is not None, explain_frame(swatch, PROFILE)
    book, bits = found
    assert bits == PROFILE.bits
    return book


def test_clean_frame_roundtrip(tmp_path: Path) -> None:
    book = _dictionary()
    image = render_packet(KIND_DATA, 7, BODY, PROFILE)
    packet = extract_packet(image, [PROFILE], book)
    if packet is None:
        _save(tmp_path / 'clean.png', image)
    assert packet is not None, explain_frame(image, PROFILE)
    assert packet.kind == KIND_DATA
    assert packet.seq == 7
    assert packet.body == BODY


def test_degraded_frame_roundtrip(tmp_path: Path) -> None:
    book = _dictionary(DEFAULT_CAPTURE)
    image = render_packet(KIND_DATA, 3, BODY, PROFILE)
    damaged = degrade_image(image, DEFAULT_CAPTURE)
    packet = extract_packet(damaged, [PROFILE], book)
    if packet is None:
        _save(tmp_path / 'damaged.png', damaged)
    assert packet is not None, explain_frame(damaged, PROFILE)
    assert packet.seq == 3
    assert packet.body == BODY


def test_upside_down_frame_roundtrip(tmp_path: Path) -> None:
    book = _dictionary(DEFAULT_CAPTURE, turn=2)
    image = np.rot90(render_packet(KIND_DATA, 1, BODY, PROFILE), 2)
    damaged = degrade_image(image, DEFAULT_CAPTURE)
    packet = extract_packet(damaged, [PROFILE], book)
    if packet is None:
        _save(tmp_path / 'turned.png', damaged)
    assert packet is not None, explain_frame(damaged, PROFILE)
    assert packet.body == BODY


def test_harsh_cast_follows_the_observed_dictionary(tmp_path: Path) -> None:
    harsh = replace(
        DEFAULT_CAPTURE,
        gamma=1.75,
        color_bias=(42.0, -32.0, 22.0),
        blur=0.5,
    )
    book = _dictionary(harsh)
    reference = PALETTE[: book.shape[0]].astype(np.float32)
    drift = float(np.mean(np.linalg.norm(book - reference, axis=1)))
    assert drift > 15
    damaged = degrade_image(render_packet(KIND_DATA, 5, BODY, PROFILE), harsh)
    packet = extract_packet(damaged, [PROFILE], book)
    if packet is None:
        _save(tmp_path / 'cast.png', damaged)
    assert packet is not None, explain_frame(damaged, PROFILE)
    assert packet.seq == 5
    assert packet.body == BODY


def test_blended_frame_does_not_invent_payload() -> None:
    book = _dictionary(DEFAULT_CAPTURE)
    first = render_packet(KIND_DATA, 0, b'aaaa-packet-body', PROFILE)
    second = render_packet(KIND_DATA, 1, b'bbbb-packet-body', PROFILE)
    blend = ((first.astype(np.float32) + second.astype(np.float32)) * 0.5).astype(np.uint8)
    packet = extract_packet(degrade_image(blend), [PROFILE], book)
    assert packet is None or packet.body in (b'aaaa-packet-body', b'bbbb-packet-body')


def test_reed_solomon_repairs_byte_errors() -> None:
    frame = build_frame(KIND_DATA, 4, b'parity-check', PROFILE)
    protected = bytearray(protect(frame, PROFILE))
    protected[10] ^= 0xFF
    protected[40] ^= 0x0F
    restored = unprotect(bytes(protected), PROFILE)
    assert restored == frame


def test_sanitize_filename() -> None:
    assert sanitize_filename('../../notes.pdf') == 'notes.pdf'
    assert sanitize_filename('..') == 'payload.bin'


def test_handshake_card_and_private_key_rejected(tmp_path: Path) -> None:
    alice = keygen(tmp_path / 'alice', 'alice')
    card = tmp_path / 'alice.card.png'
    sidecar = write_card(alice, card)
    sidecar.unlink()
    peer = load_card(card)
    assert peer.name == 'alice'
    assert peer.fingerprint == alice.fingerprint
    with pytest.raises(OpticastError, match='private key'):
        load_card(tmp_path / 'alice' / 'identity.json')


def test_file_survives_color_scale_and_keystone(tmp_path: Path) -> None:
    alice, bob = _pair(tmp_path)
    original = b'hello optical transfer ' * 30
    transfer = build_transfer(original, 'notes.txt', PROFILE, sender=alice, peer=alice.peers['bob'])
    frames = [degrade_image(image) for image, _hold, _kind, _seq in iter_units(transfer)]
    report = decrypt_frames(frames, identity=bob, profiles=(PROFILE,))
    assert report.plaintext == original
    assert report.filename == 'notes.txt'
    assert report.sender == 'alice'
    assert report.mode == 'handshake'


def test_parity_repairs_a_dropped_packet(tmp_path: Path) -> None:
    alice, bob = _pair(tmp_path)
    original = os.urandom(2000)
    transfer = build_transfer(original, 'blob.bin', PROFILE, sender=alice, peer=alice.peers['bob'])
    assert len(transfer.data_packets) >= 4
    frames = [
        degrade_image(image)
        for image, _hold, kind, seq in iter_units(transfer)
        if not (kind == KIND_DATA and seq == 1)
    ]
    report = decrypt_frames(frames, identity=bob, profiles=(PROFILE,))
    assert report.plaintext == original
    assert report.repaired >= 1


def test_wrong_receiver_and_untrusted_sender(tmp_path: Path) -> None:
    alice = keygen(tmp_path / 'alice', 'alice')
    bob = keygen(tmp_path / 'bob', 'bob')
    carol = keygen(tmp_path / 'carol', 'carol')
    bob_card = tmp_path / 'bob.card.png'
    write_card(bob, bob_card)
    trust_peer(alice, load_card(bob_card))
    alice = load_identity(tmp_path / 'alice')
    original = b'sealed for bob only'
    transfer = build_transfer(original, 'secret.bin', PROFILE, sender=alice, peer=alice.peers['bob'])
    frames = [degrade_image(image) for image, _hold, _kind, _seq in iter_units(transfer)]
    with pytest.raises(OpticastError, match='different receiver'):
        decrypt_frames(frames, identity=carol, profiles=(PROFILE,))
    with pytest.raises(OpticastError, match='trust store'):
        decrypt_frames(frames, identity=bob, profiles=(PROFILE,))


def test_passphrase_roundtrip_and_rejection(tmp_path: Path) -> None:
    original = b'passphrase path'
    transfer = build_transfer(original, 'note.txt', PROFILE, password='correct horse')
    frames = [degrade_image(image) for image, _hold, _kind, _seq in iter_units(transfer)]
    report = decrypt_frames(frames, password='correct horse', profiles=(PROFILE,))
    assert report.plaintext == original
    assert report.mode == 'passphrase'
    with pytest.raises(OpticastError, match='passphrase'):
        decrypt_frames(frames, password='wrong horse', profiles=(PROFILE,))


def _grid(bits: int, cols: int, cell: int) -> Profile:
    return Profile(
        name='test',
        cols=cols,
        rows=32,
        block_data=32,
        nsym=8,
        fps=8,
        repeat=2,
        group_size=4,
        cell_px=cell,
        canvas=(1920, 1080),
        bits=bits,
    )


def test_video_announces_its_own_bit_depth(tmp_path: Path) -> None:
    told = _grid(4, 80, 16)
    actual = replace(told, bits=5)
    alice, bob = _pair(tmp_path)
    original = b'five bits from the picture'
    transfer = build_transfer(original, 'five.bin', actual, sender=alice, peer=alice.peers['bob'])
    frames = [degrade_image(image) for image, _hold, _kind, _seq in iter_units(transfer)]
    report = decrypt_frames(frames, identity=bob, profiles=(told,))
    assert report.plaintext == original
    assert report.bits == 5


def test_capture_pipeline(tmp_path: Path) -> None:
    alice, bob = _pair(tmp_path)
    original = bytes(range(250)) * 2
    profile = replace(PROFILE, fps=4, repeat=2)
    transfer = build_transfer(original, 'capture.bin', profile, sender=alice, peer=alice.peers['bob'])
    clean = tmp_path / 'clean.mp4'
    write_transfer_video(transfer, clean)
    captured = tmp_path / 'captured.mp4'
    simulate_units(
        ((image, 1, kind, seq) for image, _hold, kind, seq in _reread(clean)),
        captured,
        DEFAULT_CAPTURE,
    )
    probed = probe_video(captured, profiles=(profile,))
    assert probed.header_ok, probed.note
    assert probed.missing == [], probed.note
    report = decrypt_video(captured, identity=bob, profiles=(profile,))
    assert report.plaintext == original


def test_cli_handshake_and_unknown_peer(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    alice_dir = tmp_path / 'alice'
    bob_dir = tmp_path / 'bob'
    assert main(['keygen', '--name', 'alice', '--out', str(alice_dir)]) == 0
    assert main(['keygen', '--name', 'bob', '--out', str(bob_dir)]) == 0
    alice_card = tmp_path / 'alice.card.png'
    bob_card = tmp_path / 'bob.card.png'
    assert main(['card', '--identity', str(alice_dir), '--out', str(alice_card)]) == 0
    assert main(['card', '--identity', str(bob_dir), '--out', str(bob_card)]) == 0
    assert main(['handshake', '--identity', str(alice_dir), '--card', str(bob_card)]) == 0
    assert main(['handshake', '--identity', str(bob_dir), '--card', str(alice_card)]) == 0
    text = capsys.readouterr().out
    assert 'Offline handshake recorded.' in text
    payload = tmp_path / 'payload.txt'
    payload.write_text('x', encoding='utf-8')
    code = main(
        [
            'encrypt',
            '--identity', str(alice_dir),
            '--peer', 'nobody',
            '--input', str(payload),
            '--output', str(tmp_path / 'out.mp4'),
        ]
    )
    assert code == 1
    assert 'not a trusted receiver' in capsys.readouterr().err


def _pair(tmp_path: Path):
    alice = keygen(tmp_path / 'alice', 'alice')
    bob = keygen(tmp_path / 'bob', 'bob')
    write_card(alice, tmp_path / 'alice.card.png')
    write_card(bob, tmp_path / 'bob.card.png')
    trust_peer(alice, load_card(tmp_path / 'bob.card.png'))
    trust_peer(bob, load_card(tmp_path / 'alice.card.png'))
    return load_identity(tmp_path / 'alice'), load_identity(tmp_path / 'bob')


def _reread(path: Path):
    """Decode the played file once, the way a screen receives it, then tag nothing.

    simulate_units only needs the picture and a hold count. Kind and seq are unused there.
    Reading the compressed file back is the first generation of damage.
    """
    from opticast.video import iter_video_frames

    for frame in iter_video_frames(path):
        yield frame, 1, 0, 0

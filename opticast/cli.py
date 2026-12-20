"""Operator commands for the offline handshake, the sender, and the receiver."""

from __future__ import annotations

import argparse
import getpass
import sys
from dataclasses import replace
from pathlib import Path

from opticast import __version__
from opticast.errors import OpticastError
from opticast.identity import keygen, load_card, load_identity, trust_peer, write_card
from opticast.simulate import DEFAULT_CAPTURE, simulate_units
from opticast.protocol import DEFAULT_BITS, color_count
from opticast.transfer import (
    build_transfer,
    decrypt_video,
    frame_count,
    probe_video,
    resolve_profile,
    sanitize_filename,
    write_transfer_video,
)
from opticast.video import iter_video_frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='opticast',
        description=(
            'Encrypt a file into a video, play that video full screen, record it with a capture card '
            'in OBS, and decrypt the recording back into the original file. The two computers exchange '
            'public handshake cards offline. Nothing in this tool opens a network connection.'
        ),
    )
    parser.add_argument('--version', action='version', version=f'opticast {__version__}')
    sub = parser.add_subparsers(dest='cmd', required=True)

    key = sub.add_parser('keygen', help='Create a local identity (a keypair that stays on this computer).')
    key.add_argument('--name', required=True, help='Short name, for example sender or receiver.')
    key.add_argument('--out', required=True, type=Path, help='Folder that will hold identity.json.')

    card = sub.add_parser('card', help='Export the public handshake card (PNG + JSON).')
    card.add_argument('--identity', required=True, type=Path)
    card.add_argument('--out', required=True, type=Path, help='PNG path. A .json twin is written beside it.')

    hand = sub.add_parser('handshake', help='Import someone else\'s public card into this identity.')
    hand.add_argument('--identity', required=True, type=Path)
    hand.add_argument('--card', required=True, type=Path, help='Their PNG or JSON card.')

    finger = sub.add_parser('fingerprint', help='Show the fingerprint of an identity or a card.')
    finger.add_argument('--identity', type=Path)
    finger.add_argument('--card', type=Path)

    enc = sub.add_parser('encrypt', help='Seal a file and write the transfer video.')
    enc.add_argument('--input', required=True, type=Path)
    enc.add_argument('--output', required=True, type=Path, help='MP4 to play full screen on the sending computer.')
    enc.add_argument('--identity', type=Path, help='Sender identity. Required with --peer.')
    enc.add_argument('--peer', help='Receiver name already imported with handshake.')
    enc.add_argument('--password', help='Shared passphrase. Use this or --peer.')
    enc.add_argument('--password-prompt', action='store_true', help='Ask for the passphrase without showing it.')
    enc.add_argument('--profile', default='robust', choices=('robust', 'fast'))
    enc.add_argument('--fps', type=int, help='Playback frame rate. Keep this well below the capture frame rate.')
    enc.add_argument('--repeat', type=int, help='How many times each packet is drawn. Higher survives more dropped frames.')
    enc.add_argument(
        '--bits',
        type=int,
        default=DEFAULT_BITS,
        help='Bits per cell. 4 is 16 colors, 5 is 32. Written on the color frames, so decrypt does not need it.',
    )
    enc.add_argument('--force', action='store_true')

    dec = sub.add_parser('decrypt', help='Rebuild the original file from a capture-card recording.')
    dec.add_argument('--input', required=True, type=Path, help='Video exported from OBS.')
    dec.add_argument('--output', type=str, help='File or folder. Default: the original name in the current folder.')
    dec.add_argument('--identity', type=Path, help='Receiver identity, for a handshake-sealed video.')
    dec.add_argument('--password', help='Shared passphrase, for a passphrase-sealed video.')
    dec.add_argument('--password-prompt', action='store_true')
    dec.add_argument('--force', action='store_true')

    probe = sub.add_parser('probe', help='Check a recording without decrypting it.')
    probe.add_argument('--input', required=True, type=Path)

    sim = sub.add_parser('simulate', help='Make an OBS-like damaged copy of a transfer video, for a dry run.')
    sim.add_argument('--input', required=True, type=Path)
    sim.add_argument('--output', required=True, type=Path)
    sim.add_argument('--width', type=int, default=DEFAULT_CAPTURE.width)
    sim.add_argument('--height', type=int, default=DEFAULT_CAPTURE.height)
    sim.add_argument('--gamma', type=float, default=DEFAULT_CAPTURE.gamma)
    sim.add_argument('--force', action='store_true')

    args = parser.parse_args(argv)
    try:
        if args.cmd == 'keygen':
            identity = keygen(args.out, args.name)
            print(f'Identity {identity.name}')
            print(f'Folder {identity.path}')
            print(f'Fingerprint {identity.fingerprint}')
            print('The private key stays in this folder. Export a card to hand to the other computer.')
        elif args.cmd == 'card':
            identity = load_identity(args.identity)
            sidecar = write_card(identity, args.out)
            print(f'Card {args.out}')
            print(f'JSON {sidecar}')
            print(f'{identity.name}  {identity.fingerprint}')
            print('Carry the PNG or the JSON to the other computer. Compare the fingerprint in person.')
        elif args.cmd == 'handshake':
            identity = load_identity(args.identity)
            peer = load_card(args.card)
            trust_peer(identity, peer)
            print('Offline handshake recorded.')
            print(f'  {identity.name:<16} {identity.fingerprint}')
            print(f'  {peer.name:<16} {peer.fingerprint}')
            print('Compare these two fingerprints with the other person. They are not checked over a network.')
        elif args.cmd == 'fingerprint':
            if bool(args.identity) == bool(args.card):
                raise OpticastError('Pass either --identity or --card.')
            if args.identity:
                identity = load_identity(args.identity)
                print(f'{identity.name}  {identity.fingerprint}')
            else:
                peer = load_card(args.card)
                print(f'{peer.name}  {peer.fingerprint}')
        elif args.cmd == 'encrypt':
            _encrypt(args)
        elif args.cmd == 'decrypt':
            _decrypt(args)
        elif args.cmd == 'probe':
            _probe(args.input)
        elif args.cmd == 'simulate':
            _simulate(args)
        else:
            parser.error(f'unknown command {args.cmd}')
    except OpticastError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


def _encrypt(args: argparse.Namespace) -> None:
    if not args.input.is_file():
        raise OpticastError(f'No file at {args.input}.')
    if args.output.exists() and not args.force:
        raise OpticastError(f'{args.output} already exists. Pass --force to overwrite it.')
    password = _password(args)
    profile = resolve_profile(args.profile, fps=args.fps, repeat=args.repeat, bits=args.bits)
    sender = None
    peer = None
    if args.peer:
        if args.identity is None:
            raise OpticastError('Sealing for a peer needs --identity.')
        sender = load_identity(args.identity)
        peer = sender.peers.get(args.peer)
        if peer is None:
            known = ', '.join(sorted(sender.peers)) or '(none)'
            raise OpticastError(
                f'{args.peer!r} is not a trusted receiver for {sender.name}. '
                f'Trusted peers: {known}. Import their card with opticast handshake.'
            )
    elif not password:
        raise OpticastError('Pass --peer after the offline handshake, or pass --password.')
    data = args.input.read_bytes()
    transfer = build_transfer(
        data,
        args.input.name,
        profile,
        sender=sender,
        peer=peer,
        password=password,
    )
    seconds = frame_count(transfer) / profile.fps
    print(
        f'Profile {profile.name}, {profile.bits} bits ({color_count(profile.bits)} colors), '
        f'{transfer.manifest.data_packets} data packets, '
        f'{len(transfer.parity_packets)} parity packets, {frame_count(transfer)} frames, '
        f'{_clock(seconds)} at {profile.fps} fps.'
    )
    frames = write_transfer_video(transfer, args.output)
    who = peer.name if peer is not None else 'passphrase'
    print(f'Wrote {args.output} ({frames} frames) sealed for {who}.')
    print(
        'Play it full screen with the quiet margin visible. '
        'Record from the opening color frames through the end card.'
    )


def _decrypt(args: argparse.Namespace) -> None:
    identity = load_identity(args.identity) if args.identity else None
    password = _password(args)
    report = decrypt_video(args.input, identity=identity, password=password)
    dest = _destination(args.output, report.filename, args.force)
    dest.write_bytes(report.plaintext)
    sender = f' from {report.sender}' if report.sender else ''
    repaired = f', {report.repaired} packet(s) repaired' if report.repaired else ''
    print(
        f'Recovered {dest} ({len(report.plaintext)} bytes){sender} '
        f'[{report.mode}{repaired}].'
    )
    print(
        f'Capture: {report.frames_locked} locked frames out of {report.frames_seen} read, '
        f'{report.palette_frames} color-dictionary frames, {report.packets} data packets, '
        f'{report.bits} bits ({color_count(report.bits)} colors) read from the video.'
    )


def _probe(path: Path) -> None:
    report = probe_video(path)
    print(f'Frames read: {report.frames_seen}')
    print(f'Frames locked: {report.frames_locked}')
    print(f'Color-dictionary frames: {report.palette_frames}')
    if report.bits:
        print(f'Bits per cell: {report.bits} ({color_count(report.bits)} colors)')
    if report.header_ok:
        print(f'File name in the video: {report.filename}')
        print(f'Data packets: {report.data_found} of {report.data_total}')
        if report.repaired:
            print(f'Packets recoverable by parity: {report.repaired}')
        if report.missing:
            shown = ', '.join(str(i) for i in report.missing[:12])
            print(f'Missing packets: {shown}')
    print(report.note)


def _simulate(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.force:
        raise OpticastError(f'{args.output} already exists. Pass --force to overwrite it.')
    if args.width % 2 or args.height % 2 or args.width < 160 or args.height < 120:
        raise OpticastError('Simulated capture width and height must be even and at least 160x120.')
    settings = replace(
        DEFAULT_CAPTURE,
        width=args.width,
        height=args.height,
        gamma=args.gamma,
    )

    def units():
        for frame in iter_video_frames(args.input):
            yield frame, 1, 0, 0

    count = simulate_units(units(), args.output, settings)
    print(
        f'Wrote {args.output} ({count} frames) at {settings.width}x{settings.height}, '
        f'gamma {settings.gamma}.'
    )
    print('This stands in for a capture card: color shift, rescale, letterbox, and mixed frames.')


def _password(args: argparse.Namespace) -> str | None:
    if args.password and args.password_prompt:
        raise OpticastError('Pass the passphrase once, either --password or --password-prompt.')
    if args.password_prompt:
        first = getpass.getpass('Passphrase: ')
        second = getpass.getpass('Repeat passphrase: ')
        if first != second:
            raise OpticastError('The two passphrases did not match.')
        if not first:
            raise OpticastError('The passphrase is empty.')
        return first
    return args.password


def _destination(text: str | None, filename: str, force: bool) -> Path:
    if not text:
        text = '.'
    as_dir = text.endswith(('/', '\\')) or text == '.'
    path = Path(text)
    safe = sanitize_filename(filename)
    if as_dir or path.is_dir() or path.suffix == '':
        path.mkdir(parents=True, exist_ok=True)
        dest = (path / safe).resolve()
        if path.resolve() not in dest.parents:
            raise OpticastError('The recovered name escapes the output folder.')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        dest = path
    if dest.exists() and not force:
        raise OpticastError(f'{dest} already exists. Pass --force to overwrite it.')
    return dest


def _clock(seconds: float) -> str:
    total = int(round(seconds))
    return f'{total // 60}:{total % 60:02d}'

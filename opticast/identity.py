"""Offline handshake.

The two computers never open a network connection to each other. Each one
generates a keypair, exports a public card (a QR image plus a JSON twin), and
the operator carries that card across on a USB stick or a photo of the screen.
Importing the card records the peer. Later videos are sealed to the receiver's
public key and signed by the sender's private key.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import qrcode
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from PIL import Image, ImageDraw, ImageFont
from qrcode.constants import ERROR_CORRECT_H

from opticast.errors import OpticastError

_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$')
_INFO = b'opticast-v1-seal'


@dataclass(frozen=True)
class Peer:
    name: str
    x25519: bytes
    ed25519: bytes

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.x25519, self.ed25519)


@dataclass
class Identity:
    name: str
    x25519_private: X25519PrivateKey
    x25519_public: bytes
    ed25519_private: Ed25519PrivateKey
    ed25519_public: bytes
    path: Path
    peers: dict[str, Peer]

    def peer_by_ed25519(self, public: bytes) -> Peer | None:
        for peer in self.peers.values():
            if peer.ed25519 == public:
                return peer
        return None

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.x25519_public, self.ed25519_public)


def fingerprint(x25519: bytes, ed25519: bytes) -> str:
    digest = hashlib.sha256(x25519 + ed25519).hexdigest()[:24].upper()
    return '-'.join(digest[i : i + 4] for i in range(0, 24, 4))


def check_name(name: str) -> str:
    if not _NAME.fullmatch(name):
        raise OpticastError('Name must be 1-32 characters: letters, digits, dot, underscore, or hyphen.')
    return name


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode('ascii')


def _unb64(text: str, what: str) -> bytes:
    try:
        raw = base64.b64decode(text, validate=True)
    except Exception as exc:
        raise OpticastError(f'The handshake card has an invalid {what}.') from exc
    if len(raw) != 32:
        raise OpticastError(f'The handshake card has an invalid {what}.')
    return raw


def _raw_private(key: X25519PrivateKey | Ed25519PrivateKey) -> bytes:
    return key.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )


def _raw_public(key: X25519PrivateKey | Ed25519PrivateKey) -> bytes:
    return key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def _write_private(path: Path, text: str) -> None:
    path.write_text(text, encoding='utf-8')
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def keygen(directory: Path, name: str) -> Identity:
    name = check_name(name)
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / 'identity.json'
    if dest.exists():
        raise OpticastError(f'{dest} already exists. Choose another folder, or remove it yourself first.')
    x_priv = X25519PrivateKey.generate()
    e_priv = Ed25519PrivateKey.generate()
    record = {
        'v': 1,
        'name': name,
        'created': datetime.now(timezone.utc).isoformat(),
        'x25519_private': _b64(_raw_private(x_priv)),
        'x25519_public': _b64(_raw_public(x_priv)),
        'ed25519_private': _b64(_raw_private(e_priv)),
        'ed25519_public': _b64(_raw_public(e_priv)),
    }
    _write_private(dest, json.dumps(record, indent=2))
    return load_identity(directory)


def load_identity(directory: Path) -> Identity:
    dest = directory / 'identity.json'
    if not dest.is_file():
        raise OpticastError(f'No identity at {dest}. Run opticast keygen first.')
    try:
        data = json.loads(dest.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise OpticastError(f'{dest} is not valid JSON.') from exc
    try:
        x_priv = X25519PrivateKey.from_private_bytes(_unb64(data['x25519_private'], 'secret'))
        e_priv = Ed25519PrivateKey.from_private_bytes(_unb64(data['ed25519_private'], 'secret'))
        x_pub = _unb64(data['x25519_public'], 'public key')
        e_pub = _unb64(data['ed25519_public'], 'public key')
        name = check_name(data['name'])
    except (KeyError, OpticastError) as exc:
        raise OpticastError(f'{dest} is not an Opticast identity.') from exc
    if _raw_public(x_priv) != x_pub or _raw_public(e_priv) != e_pub:
        raise OpticastError(f'{dest} does not match its own public keys.')
    peers: dict[str, Peer] = {}
    peer_dir = directory / 'peers'
    if peer_dir.is_dir():
        for path in sorted(peer_dir.glob('*.json')):
            peer = _peer_from_mapping(json.loads(path.read_text(encoding='utf-8')), path)
            peers[peer.name] = peer
    return Identity(
        name=name,
        x25519_private=x_priv,
        x25519_public=x_pub,
        ed25519_private=e_priv,
        ed25519_public=e_pub,
        path=directory,
        peers=peers,
    )


def _peer_from_mapping(data: dict, source: Path | None = None) -> Peer:
    if not isinstance(data, dict):
        raise OpticastError('The handshake card is not an Opticast public key.')
    if 'x25519_private' in data or 'ed25519_private' in data:
        where = f' ({source})' if source else ''
        raise OpticastError(
            f'This file contains a private key{where}. Exchange the public card PNG or its .json twin only.'
        )
    try:
        name = check_name(str(data.get('name') or data.get('n') or ''))
        x_text = data.get('x25519') or data.get('x')
        e_text = data.get('ed25519') or data.get('e')
        if not isinstance(x_text, str) or not isinstance(e_text, str):
            raise KeyError
    except (KeyError, OpticastError) as exc:
        raise OpticastError('The handshake card is not an Opticast public key.') from exc
    return Peer(name=name, x25519=_unb64(x_text, 'public key'), ed25519=_unb64(e_text, 'public key'))


def public_payload(identity: Identity) -> dict[str, object]:
    return {
        'v': 1,
        'n': identity.name,
        'x': _b64(identity.x25519_public),
        'e': _b64(identity.ed25519_public),
    }


def write_card(identity: Identity, path: Path) -> Path:
    payload = json.dumps(public_payload(identity), separators=(',', ':'))
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=8, border=4)
    qr.add_data(payload)
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color='black', back_color='white').convert('RGB')
    font = ImageFont.load_default(size=32)
    small = ImageFont.load_default(size=22)
    caption_h = 170
    canvas = Image.new('RGB', (qr_img.width, qr_img.height + caption_h), 'white')
    canvas.paste(qr_img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((24, qr_img.height + 18), identity.name, fill='black', font=font)
    draw.text((24, qr_img.height + 64), identity.fingerprint, fill='black', font=small)
    draw.text((24, qr_img.height + 108), 'Opticast public handshake card', fill=(50, 50, 50), font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    sidecar = path.with_suffix('.json')
    sidecar.write_text(json.dumps(public_payload(identity), indent=2), encoding='utf-8')
    return sidecar


def _decode_qr(path: Path) -> str:
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        rgb = np.array(Image.open(path).convert('RGB'))
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    views = (
        image,
        gray,
        cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST),
    )
    detector = cv2.QRCodeDetector()
    for view in views:
        result = detector.detectAndDecode(view)
        value = result[0] if isinstance(result, tuple) else result
        if value:
            return value
    return ''


def load_card(path: Path) -> Peer:
    if not path.is_file():
        raise OpticastError(f'No handshake card at {path}.')
    if path.suffix.lower() == '.json':
        try:
            return _peer_from_mapping(json.loads(path.read_text(encoding='utf-8')), path)
        except json.JSONDecodeError as exc:
            raise OpticastError(f'{path} is not valid JSON.') from exc
    text = _decode_qr(path)
    if text:
        try:
            return _peer_from_mapping(json.loads(text), path)
        except json.JSONDecodeError:
            text = ''
    sidecar = path.with_suffix('.json')
    if sidecar.is_file():
        try:
            return _peer_from_mapping(json.loads(sidecar.read_text(encoding='utf-8')), sidecar)
        except json.JSONDecodeError as exc:
            raise OpticastError(f'{sidecar} is not valid JSON.') from exc
    raise OpticastError(
        'Could not read that handshake card. Use the PNG from opticast card, or the .json file written next to it.'
    )


def trust_peer(identity: Identity, peer: Peer) -> Path:
    existing = identity.peers.get(peer.name)
    if existing and existing.fingerprint != peer.fingerprint:
        raise OpticastError(
            f'{peer.name} is already trusted with fingerprint {existing.fingerprint}. '
            f'The card just read has fingerprint {peer.fingerprint}. '
            'A trusted key is not replaced by a different one.'
        )
    peer_dir = identity.path / 'peers'
    peer_dir.mkdir(parents=True, exist_ok=True)
    dest = peer_dir / f'{peer.name}.json'
    record = {
        'v': 1,
        'name': peer.name,
        'x25519': _b64(peer.x25519),
        'ed25519': _b64(peer.ed25519),
        'fingerprint': peer.fingerprint,
        'imported': datetime.now(timezone.utc).isoformat(),
    }
    dest.write_text(json.dumps(record, indent=2), encoding='utf-8')
    identity.peers[peer.name] = peer
    receipt_dir = identity.path / 'handshakes'
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        'v': 1,
        'local_name': identity.name,
        'local_fingerprint': identity.fingerprint,
        'peer_name': peer.name,
        'peer_fingerprint': peer.fingerprint,
        'agreed': datetime.now(timezone.utc).isoformat(),
    }
    (receipt_dir / f'{peer.name}.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    return dest


def seal_key(ephemeral: X25519PrivateKey, receiver_public: bytes, salt: bytes) -> bytes:
    shared = ephemeral.exchange(X25519PublicKey.from_public_bytes(receiver_public))
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=_INFO).derive(shared)


def open_key(receiver: X25519PrivateKey, ephemeral_public: bytes, salt: bytes) -> bytes:
    shared = receiver.exchange(X25519PublicKey.from_public_bytes(ephemeral_public))
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=_INFO).derive(shared)


def password_key(password: str, salt: bytes) -> bytes:
    if not password:
        raise OpticastError('The passphrase is empty.')
    kdf = Scrypt(salt=salt, length=32, n=2**14, r=8, p=1)
    return kdf.derive(password.encode('utf-8'))


def encrypt(key: bytes, nonce: bytes, plaintext: bytes, aad: bytes) -> bytes:
    return AESGCM(key).encrypt(nonce, plaintext, aad)


def decrypt(key: bytes, nonce: bytes, ciphertext: bytes, aad: bytes) -> bytes:
    return AESGCM(key).decrypt(nonce, ciphertext, aad)

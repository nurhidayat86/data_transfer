# Opticast

Opticast encrypts a file into a video. You play that video full screen. The other computer records the screen through an HDMI capture card (EVGA XR1 or any card OBS can see) and decrypts the recording back into the original file.

Each symbol is one of 2, 4, 8, 16, or 32 colors. `--bits` chooses that depth: 4 is 16 colors and 5 is 32. The clip opens with those colors painted as flat swatches, and the top row of each swatch frame states the bit count. The same swatches repeat before the end card. The decryptor reads the count from the picture, so it does not need `--bits`. The decryptor measures the colors it actually sees in those frames and uses that list as a dictionary. Later cells are named by whichever dictionary color is nearest, so a capture-card color cast is absorbed by the handshake instead of by a fixed threshold. A position track on every data frame repeats the packet number, which is how a skipped stretch shows up as missing packets.

The two computers do not use the network. They exchange public handshake cards once, then every later file is sealed to the receiver and signed by the sender.

## One-time offline handshake

Run this on each computer. `sender` and `receiver` are names you choose.

```powershell
cd opticast
python -m opticast keygen --name sender --out keys\sender
python -m opticast keygen --name receiver --out keys\receiver
python -m opticast card --identity keys\sender --out keys\sender.card.png
python -m opticast card --identity keys\receiver --out keys\receiver.card.png
```

Carry the two PNG files across on a USB stick, or show a card on one screen and photograph it. Then import them:

```powershell
python -m opticast handshake --identity keys\sender --card keys\receiver.card.png
python -m opticast handshake --identity keys\receiver --card keys\sender.card.png
```

Read the two fingerprints out loud and confirm they match the cards. That comparison is the handshake. The private keys never leave `identity.json`.

A shared passphrase is the other offline option. Skip the cards and pass the same `--password` to `encrypt` and `decrypt`. A handshake key also tells the receiver who sent the file. A passphrase does not.

## Send a file

```powershell
python -m opticast encrypt --identity keys\sender --peer receiver --input secret.pdf --output secret.mp4 --bits 4
```

`robust` is the default. It plays at 8 fps and draws every packet three times, so a 30 fps or 60 fps capture has several clean looks at each packet. `fast` moves more data and wants a clean 1080p recording. Both profiles can use up to 5 bits, which is 32 colors.

Play `secret.mp4` full screen in VLC or the Movies app. Leave the quiet margin on screen. The clip opens with a box, then the color swatches, then the data frames, then the swatches again, then a plus, which is the end card. Start the recording before the box and stop it after the plus. The opening swatches are the color dictionary; a recording that misses them cannot be read.

## Record in OBS

On the receiving computer:

1. Put the capture card on a 1920x1080 canvas at 30 or 60 fps. The capture frame rate should be higher than the video (8 fps for `robust`).
2. Fit the whole frame in view, including the quiet margin. Do not crop, and do not add a color filter, sharpen, or LUT.
3. Record at a high bitrate or a low CQ (x264 CRF / NVENC CQP around 16–18, or about 40 Mbps). MP4 or MKV both work.
4. Export that recording and decrypt it:

```powershell
python -m opticast decrypt --identity keys\receiver --input captured.mp4 --output restored\
```

`probe` checks the recording without decrypting. It reports how many frames locked and which packets are missing, which is the way to tune OBS before sending a real file.

```powershell
python -m opticast probe --input captured.mp4
```

## What the decoder tolerates

- **Color.** The opening swatches, and the copy before the end card, are the colors this recording uses. The decryptor stores the colors it measures there and matches every later cell to the nearest one. It does not look up a fixed red, green, or black.
- **Resolution.** A dark border on the quiet field is a rectangle. The decoder finds it and stretches that rectangle back to the original grid, so a 1080p playback captured at 720p still lines up. Keep the quiet margin inside the recorded picture.
- **Frame rate and missing data.** Each data frame writes its packet number three times, plus a checksum, and a column beacon down the side. The number has to match the packet inside the frame. A skipped stretch leaves a hole in that sequence. Packets are also repeated. A frame blended across two packets fails its check and is ignored. One lost packet in each group can be rebuilt from the XOR parity packet that follows the group. The header is drawn again at the end, so a recording that misses the start can still finish if it captured either color dictionary.

## Dry run without a capture card

`simulate` replays the damage: a crop, a little keystone, blur, gamma, a color cast, a scale into 1280x720 with black bars, blended frames, and a second encode through OpenCV.

```powershell
python -m opticast simulate --input secret.mp4 --output observed.mp4
python -m opticast decrypt --identity keys\receiver --input observed.mp4 --output restored\
```

## Install

Python 3.12+. OpenCV writes the MP4 you play and reads the recording OBS exports. A separate ffmpeg install is not required.

```powershell
cd opticast
python -m pip install -e .
```

`python -m opticast` works from this folder without that install.

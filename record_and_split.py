#!/usr/bin/env python3
"""
record_and_split.py

Usage:
  - Install dependencies: pip install sounddevice soundfile numpy matplotlib scipy
  - Run: python3 record_and_split.py --preview

Features:
  - Live waveform preview to tune input gain (close the window when ready)
  - Record 60 seconds for each label: left, right, stop, go
  - Energy-based automatic splitting of recorded audio into utterances
  - Saves segments under `data/<label>/` and writes `segments.csv`
"""

import argparse
import os
import queue
import sys
import time
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy import signal
import matplotlib.pyplot as plt


def live_preview(duration=None, samplerate=16000, channels=1, blocksize=1024):
    q = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        q.put(indata.copy())

    stream = sd.InputStream(samplerate=samplerate, channels=channels, blocksize=blocksize, callback=callback)
    stream.start()

    start = time.time()
    # Try interactive plotting first; if it fails (no DISPLAY / backend), fall back to console RMS meter
    try:
        try:
            # Try to use a GUI backend
            import matplotlib
            if os.environ.get('DISPLAY') is None and os.environ.get('WAYLAND_DISPLAY') is None:
                raise RuntimeError('No DISPLAY')
            plt.ion()
            fig, ax = plt.subplots(figsize=(10, 3))
            x = np.linspace(0, blocksize / samplerate, blocksize)
            line, = ax.plot(x, np.zeros(blocksize))
            ax.set_ylim(-0.8, 0.8)
            ax.set_xlabel('Seconds')
            ax.set_title('Live waveform - close this window when ready to record')

            while True:
                try:
                    data = q.get(timeout=0.1)
                except queue.Empty:
                    data = np.zeros((blocksize, channels), dtype=np.float32)
                mono = data[:, 0] if channels > 1 else data.ravel()
                if mono.size < blocksize:
                    mono = np.pad(mono, (0, blocksize - mono.size))
                line.set_ydata(mono[:blocksize])
                fig.canvas.draw()
                fig.canvas.flush_events()
                if duration and (time.time() - start) > duration:
                    break
                if not plt.fignum_exists(fig.number):
                    break
        finally:
            try:
                plt.close('all')
            except Exception:
                pass
    except Exception:
        # Fallback: simple terminal RMS meter
        try:
            print('GUI preview not available — showing console RMS level (press Ctrl-C to stop)')
            while True:
                try:
                    data = q.get(timeout=0.1)
                except queue.Empty:
                    data = np.zeros((blocksize, channels), dtype=np.float32)
                mono = data[:, 0] if channels > 1 else data.ravel()
                rms = np.sqrt(np.mean(mono.astype('float64') ** 2))
                bar_len = int(min(40, rms * 200))
                bar = ('#' * bar_len).ljust(40)
                print(f'RMS: {rms:.5f} [{bar}]', end='\r')
                if duration and (time.time() - start) > duration:
                    print()
                    break
        except KeyboardInterrupt:
            print('\nPreview interrupted by user')
    finally:
        stream.stop()
        stream.close()


def record_for_label(label, seconds, samplerate=16000, channels=1):
    print(f"Recording label '{label}' for {seconds} seconds. Get ready...")
    input("Press Enter to start recording...")
    print("Recording now...")
    recording = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=channels, dtype='float32')
    sd.wait()
    print("Done recording.")
    return recording.squeeze()


def energy_vad_split(audio, samplerate, frame_ms=20, hop_ms=10, energy_threshold=None, min_speech_s=0.2, pad_s=0.15):
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    frame_len = int(frame_ms * samplerate / 1000)
    hop_len = int(hop_ms * samplerate / 1000)
    if frame_len <= 0:
        frame_len = 1
    # Pad audio to fit frames
    n_frames = 1 + max(0, (len(audio) - frame_len) // hop_len)
    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(n_frames, frame_len),
        strides=(audio.strides[0] * hop_len, audio.strides[0]),
    )
    energy = np.sum(frames ** 2, axis=1) / frame_len
    # smooth energy
    win = np.ones(3) / 3.0
    energy_smooth = np.convolve(energy, win, mode='same')
    if energy_threshold is None:
        energy_threshold = np.mean(energy_smooth) + 0.5 * np.std(energy_smooth)
    mask = energy_smooth > energy_threshold
    # find contiguous regions
    segments = []
    idx = 0
    while idx < len(mask):
        if mask[idx]:
            start = idx
            while idx < len(mask) and mask[idx]:
                idx += 1
            end = idx - 1
            # convert to samples
            s_sample = max(0, int(start * hop_len - pad_s * samplerate))
            e_sample = min(len(audio), int((end * hop_len + frame_len) + pad_s * samplerate))
            duration = (e_sample - s_sample) / samplerate
            if duration >= min_speech_s:
                segments.append((s_sample, e_sample))
        else:
            idx += 1
    return segments


def save_segments(audio, samplerate, segments, out_dir, label):
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for i, (s, e) in enumerate(segments, 1):
        filename = f"{label}_{datetime.utcnow().strftime('%Y%m%dT%H%M%S')}_{i:03d}.wav"
        path = os.path.join(out_dir, filename)
        sf.write(path, audio[s:e], samplerate)
        saved.append(path)
    return saved


def main():
    parser = argparse.ArgumentParser(description='Record labeled audio and auto-split segments')
    parser.add_argument('--samplerate', '-r', type=int, default=16000)
    parser.add_argument('--channels', '-c', type=int, default=1)
    parser.add_argument('--duration', '-d', type=int, default=60, help='seconds per label')
    parser.add_argument('--preview', action='store_true', help='show live waveform preview to tune gain')
    parser.add_argument('--out', '-o', default='data', help='output base directory')
    args = parser.parse_args()

    labels = ['left', 'right', 'stop', 'go']

    if args.preview:
        print('Starting live waveform preview. Close the plot window when done tuning.')
        live_preview(duration=None, samplerate=args.samplerate, channels=args.channels)

    recordings = {}
    for label in labels:
        rec = record_for_label(label, args.duration, samplerate=args.samplerate, channels=args.channels)
        recordings[label] = rec

    print('All recordings finished. Now splitting into segments using simple energy VAD...')
    all_saved = []
    csv_lines = ["filename,label,start_sample,end_sample,sample_rate"]
    for label, audio in recordings.items():
        segments = energy_vad_split(audio, args.samplerate)
        print(f"Detected {len(segments)} segments for label '{label}'")
        out_dir = os.path.join(args.out, label)
        saved = save_segments(audio, args.samplerate, segments, out_dir, label)
        for p, (s, e) in zip(saved, segments):
            csv_lines.append(f"{p},{label},{s},{e},{args.samplerate}")
        all_saved.extend(saved)

    # write CSV
    csv_path = os.path.join(args.out, 'segments.csv')
    with open(csv_path, 'w') as f:
        f.write('\n'.join(csv_lines))

    print(f"Saved {len(all_saved)} segment files under {args.out}")
    print(f"CSV manifest: {csv_path}")
    print('Done.')


if __name__ == '__main__':
    main()

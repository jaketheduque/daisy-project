#!/usr/bin/env python3
"""
rf_capture.py — Capture and save raw 433 MHz RF signals from the XIAO nRF52840.

Usage:
  pip install pyserial
  python3 rf_capture.py --port /dev/ttyACM0     # listen and save signals
  python3 rf_capture.py --list                   # list saved signals

Captured signals are saved to saved_signals/ as JSON files.
Each file contains pulse durations (microseconds) with sign encoding:
  positive = pin was HIGH for that duration
  negative = pin was LOW for that duration
"""

import argparse
import json
import os
import sys
from datetime import datetime

import serial


SAVE_DIR = "saved_signals"


def ensure_save_dir():
    os.makedirs(SAVE_DIR, exist_ok=True)


def parse_raw_line(line):
    """Parse a '[RF_RAW] 350,-1050,...' CSV line into a list of ints."""
    prefix = "[RF_RAW] "
    if not line.startswith(prefix):
        return None
    payload = line[len(prefix):].strip()
    # Skip the "N pulses captured:" header line
    if "pulses" in payload:
        return None
    try:
        pulses = [int(p) for p in payload.split(",") if p.strip()]
        return pulses
    except ValueError:
        return None


def capture(ser):
    """Monitor serial and save each captured signal to a JSON file."""
    ensure_save_dir()
    count = 0
    print("Listening for RF signals... (Ctrl-C to stop)")
    print(f"Signals will be saved to {SAVE_DIR}/\n")

    try:
        while True:
            raw = ser.readline()
            if not raw:
                continue
            try:
                line = raw.decode("utf-8", errors="replace").strip()
            except Exception:
                continue

            if not line:
                continue

            # Print all serial output so user can see inference too
            print(line)

            pulses = parse_raw_line(line)
            if pulses is None:
                continue

            count += 1
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"signal_{ts}_{count:03d}.json"
            filepath = os.path.join(SAVE_DIR, filename)

            signal_data = {
                "timestamp": datetime.now().isoformat(),
                "pulse_count": len(pulses),
                "pulses": pulses,
            }

            with open(filepath, "w") as f:
                json.dump(signal_data, f, indent=2)

            print(f"\n>>> Saved signal #{count}: {filepath} ({len(pulses)} pulses)\n")

    except KeyboardInterrupt:
        print(f"\nStopped. Captured {count} signal(s).")


def list_signals():
    """List all saved signal files."""
    ensure_save_dir()
    files = sorted(f for f in os.listdir(SAVE_DIR) if f.endswith(".json"))
    if not files:
        print("No saved signals found.")
        return

    print(f"{'#':<4} {'File':<45} {'Pulses':<8} {'Timestamp'}")
    print("-" * 80)
    for i, fname in enumerate(files, 1):
        filepath = os.path.join(SAVE_DIR, fname)
        try:
            with open(filepath) as f:
                data = json.load(f)
            pulse_count = data.get("pulse_count", "?")
            ts = data.get("timestamp", "?")
        except Exception:
            pulse_count = "?"
            ts = "?"
        print(f"{i:<4} {fname:<45} {pulse_count:<8} {ts}")


def main():
    parser = argparse.ArgumentParser(description="Capture and save raw 433 MHz RF signals")
    parser.add_argument("--port", "-p", default="/dev/ttyACM0", help="Serial port (default: /dev/ttyACM0)")
    parser.add_argument("--baud", "-b", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--list", "-l", action="store_true", help="List saved signals")
    args = parser.parse_args()

    if args.list:
        list_signals()
        return

    ser = serial.Serial(args.port, args.baud, timeout=1)

    try:
        capture(ser)
    finally:
        ser.close()


if __name__ == "__main__":
    main()

"""Phase 0: PySerial logger for controlled MQ135 banana trials."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import time
import serial
from config.settings import BAUD_RATE, DATA_RAW_GAS


def log_trial(port: str, trial_id: str, label: str, duration_sec: int = 300) -> Path:
    DATA_RAW_GAS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = DATA_RAW_GAS / f"{trial_id}_{label}_{stamp}.csv"

    print(f"[SmartFresh] Connecting to {port} at {BAUD_RATE} baud...")
    with serial.Serial(port, BAUD_RATE, timeout=2) as ser, out_path.open("w", newline="") as f:
        time.sleep(2.0)  # Wait for Arduino UNO auto-reset
        writer = csv.writer(f)
        writer.writerow(["iso_time", "timestamp_ms", "raw_adc", "mode", "trial_id", "label"])
        start = time.time()

        try:
            while (time.time() - start) < duration_sec:
                raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw_line or raw_line.startswith("timestamp_ms"):
                    continue
                parts = raw_line.split(",")
                if len(parts) < 2:
                    continue
                ts_ms = parts[0].strip()
                adc = parts[1].strip()
                mode = parts[2].strip() if len(parts) > 2 else "RAW"
                if not adc.isdigit():
                    continue
                row = [
                    datetime.now().isoformat(timespec="seconds"),
                    ts_ms,
                    int(adc),
                    mode,
                    trial_id,
                    label,
                ]
                writer.writerow(row)
                f.flush()
                print(f"Logged -> {row}")
        except KeyboardInterrupt:
            print("\n[SmartFresh] Logging stopped by user.")

    print(f"[SmartFresh] Saved trial CSV to {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Log MQ135 readings from Arduino Serial.")
    parser.add_argument("--port", default="COM3", help="Serial port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--trial", required=True, help="Unique trial ID (e.g. trial_02)")
    parser.add_argument(
        "--label",
        required=True,
        help="Ground-truth stage (Fresh/Ripe/Overripe/Spoiled/Baseline)",
    )
    parser.add_argument("--duration", type=int, default=300, help="Recording duration in seconds")
    args = parser.parse_args()
    log_trial(args.port, args.trial, args.label, args.duration)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_GAS = BASE_DIR / "data" / "raw_gas"
DATA_RAW_IMAGES = BASE_DIR / "data" / "raw_images"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

DEFAULT_SERIAL_PORT = "COM3"
BAUD_RATE = 9600
ROLLING_WINDOW = 10

STAGE_TO_ARDUINO_CMD = {
    "Fresh": "F",
    "Ripe": "R",
    "Overripe": "R",
    "Spoiled": "S",
}

# SmartFresh — Multimodal Food Freshness Monitoring System

An experimental Computer Science & IoT prototype built for **Science Fest 2026**
(*Eco-Sense: AI & Bio-Solutions for Climate Resilience* and *The Circular Blueprint: Turning Trash into Treasure*).

## System Architecture
1. **Hardware Bridge (`hardware/mq135_serial_bridge/mq135_serial_bridge.ino`):**
   Arduino UNO streams `timestamp_ms,raw_adc,mode` over USB Serial (9600 baud) and listens for closed-loop AI state commands (`F`, `R`, `S`, `L`) to drive the 16x2 I2C LCD, status LEDs, and buzzer.
2. **Gas ML Pipeline (`src/serial_logger.py`, `src/features_gas.py`, `src/train_gas_model.py`):**
   Engineers rolling mean, rolling std, ambient baseline delta, baseline ratio, and rate-of-change slope from real trial logs, then trains interpretable Decision Tree and Random Forest classifiers using trial-aware splitting (`GroupShuffleSplit`).
3. **Visual Modality (`src/vision_features.py`, `src/train_vision_model.py`):**
   Extracts OpenCV HSV color ratios (green, yellow, brown, dark spot) and Laplacian texture variance from webcam or controlled banana photographs.
4. **Multimodal Fusion & Dashboard (`src/fusion.py`, `app/dashboard.py`):**
   Displays live sensor trends, visual features, confidence-weighted late fusion, modality disagreement warnings, and supports Replay Mode using recorded real CSVs.
5. **Browser Workbench (`src/App.tsx`):**
   Includes an interactive React + Web Serial + Webcam workbench for inspecting trials, training models, and exporting repository files.

## Quick Start (Python / Streamlit)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Phase 0: Log real trials from Arduino
python -m src.serial_logger --port COM3 --trial trial_02_fresh --label Fresh

# Phase 2: Train Gas ML pipeline
python -m src.train_gas_model

# Phase 3: Train Vision ML pipeline
python -m src.train_vision_model

# Phase 4: Launch Streamlit dashboard
streamlit run app/dashboard.py
```

## Scientific & Academic Disclaimers
- The **MQ135** is a broad-spectrum metal-oxide sensor sensitive to VOCs, ammonia, alcohol, smoke, temperature, and humidity—it is **not** a dedicated microbial food-safety sensor.
- Visual ripeness and skin browning do **not** establish microbiological safety.
- All models are trained solely on documented experimental trials and presented transparently as an experimental prototype.

from __future__ import annotations

import os
import time
from pathlib import Path

import paho.mqtt.client as mqtt

MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MODELS = Path(os.getenv("MODELS_DIR", "models"))


def connect(client_id: str) -> mqtt.Client:
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    while True:
        try:
            c.connect(MQTT_HOST, 1883)
            return c
        except OSError:
            print("waiting for MQTT broker...", flush=True)
            time.sleep(2)

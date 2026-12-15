"""Master side of the MMN (Raspberry Pi / Cortex-A72): wake the ESP32, read and check one frame.

Frame (24 bytes, little-endian): 5 x float32 (temperature, humidity, illuminance, eco2, tvoc),
uint8 status, uint8 seq, uint16 CRC-16/CCITT-FALSE over the first 22 bytes.

    pip install smbus2 gpiozero
    python -m firmware.master.mmn_reader        # prints one reading

`read_frame()` returns {variable: value or None}; None means the sensor failed (availability rule).
"""
from __future__ import annotations

import math
import struct
import time

I2C_BUS, ADDRESS, WAKE_GPIO = 1, 0x08, 17  # BCM 17 -> ESP32 GPIO4
FMT = "<5fBBH"
VARS = ("temperature", "humidity", "illuminance", "eco2", "tvoc")
ST_DHT, ST_BH, ST_CCS, ST_CCS_OLD, ST_NOT_READY = 1, 2, 4, 8, 128
FAILED_BY_BIT = {ST_DHT: ("temperature", "humidity"), ST_BH: ("illuminance",), ST_CCS: ("eco2", "tvoc"),
                 ST_CCS_OLD: ("eco2", "tvoc")}


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def decode(raw: bytes) -> tuple[dict[str, float | None], int, int] | None:
    """Return (values, status, seq), or None if the frame is corrupt or not ready."""
    if len(raw) != 24:
        return None
    *vals, status, seq, crc = struct.unpack(FMT, raw)
    if status & ST_NOT_READY or crc16(raw[:22]) != crc:
        return None
    values = {v: (None if math.isnan(x) else float(x)) for v, x in zip(VARS, vals, strict=True)}
    for bit, names in FAILED_BY_BIT.items():
        if status & bit:
            for n in names:
                values[n] = None
    return values, status, seq


def read_frame(bus=None, wake=None, timeout_s: float = 3.0, last_seq: int | None = None):
    from smbus2 import (  # imported here so decode() can be tested without hardware
        SMBus,
        i2c_msg,
    )

    own_bus = bus is None
    bus = bus or SMBus(I2C_BUS)
    if wake is None:
        from gpiozero import OutputDevice
        wake = OutputDevice(WAKE_GPIO)
    try:
        wake.on()
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            time.sleep(0.25)
            try:
                msg = i2c_msg.read(ADDRESS, 24)
                bus.i2c_rdwr(msg)
            except OSError:
                continue  # ESP32 still waking up
            out = decode(bytes(msg))
            if out and out[2] != last_seq:
                return out
        return None  # node did not answer: the edge coordinator treats it as a lost node
    finally:
        wake.off()
        if own_bus:
            bus.close()


if __name__ == "__main__":
    print(read_frame())

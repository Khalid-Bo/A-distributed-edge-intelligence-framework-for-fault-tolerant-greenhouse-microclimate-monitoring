# Node firmware (Multisensory Monitoring Node)

| Part | Path | Runs on |
|---|---|---|
| Sensor co-processor, v4 | `esp32/micgms_node/micgms_node.ino` | ESP32 (I2C slave of the master, I2C master of the sensors) |
| Frame reader | `master/mmn_reader.py` | Master board (Cortex-A72, Linux) |
| Original v3 (as used for the paper prototype) | `esp32/original/` | ESP32 |

## What changed in v4

| Change | Why |
|---|---|
| Sensors are read in `loop()` after wake-up, not in the I2C request callback | Reading the DHT22 takes about 250 ms; doing it inside `onRequest()` blocks the bus and the master gets timeouts or old bytes |
| Failed readings are sent as NaN with a status bit, not 0.0 or -0.0 | 0 °C, 0 % or 0 lux look like valid values, so the availability rule could not see the fault |
| Sequence number and CRC16 in every frame | The master can reject corrupted frames and frames it already read |
| CCS811: wait for data-ready, check the error flag, feed DHT22 temperature and humidity for compensation | More accurate eCO₂ and TVOC, and stale values are flagged instead of silently repeated |
| BH1750 in one-time mode, error codes checked | Powers down between readings; negative error codes no longer pass as light values |
| Node stays awake until the master has read the frame, then returns to light sleep | No lost requests, minimum awake time |
| Serial debug compiled out (`#define DEBUG 0`) | Serial output is slow and costs energy |

Wiring is unchanged from v3: slave bus GPIO21/22, sensor bus GPIO26/27, DHT22 on GPIO25, wake line on GPIO4.
The frame format changed (20 bytes in v3, 24 bytes in v4), so the master must use `master/mmn_reader.py`.

Never commit Wi-Fi or broker credentials.

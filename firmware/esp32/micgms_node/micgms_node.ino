/*
 * MICGMS Multisensory Monitoring Node (MMN): ESP32 sensor co-processor, firmware v4
 *
 * Role (paper, Section 3.1): the ESP32 is the I2C SLAVE of the node's master board (Cortex-A72, Linux).
 * It reads the DHT22, BH1750 and CCS811 on its own I2C bus and hands one packed frame to the master.
 *
 * Cycle:  master raises WAKE pin -> ESP32 leaves light sleep -> reads all sensors -> frame ready
 *         -> master reads the frame over I2C -> ESP32 goes back to light sleep.
 *
 * Changes from v3 (why they matter for fault tolerance):
 *  1. Sensors are read in loop(), NOT inside the I2C request callback. Reading the DHT22 takes ~250 ms;
 *     doing it in onRequest() stretches the bus and makes the master time out or receive stale bytes.
 *  2. A failed reading is sent as NaN plus a status bit, never as 0.0 or -0.0. A temperature of 0 °C or
 *     0 lux looks valid, so the master's availability rule could not see the fault.
 *  3. Every frame carries a sequence number and a CRC16, so the master can reject corrupted or stale frames.
 *  4. CCS811: data-ready is polled, errors are checked, and DHT22 temperature/humidity are fed to its
 *     environmental compensation (better eCO2/TVOC accuracy).
 *  5. BH1750 in one-time mode: it powers down between measurements (lower energy); its negative error
 *     codes are detected.
 *  6. Debug printing is compiled out by default (Serial is slow and costs energy).
 *
 * Frame (24 bytes, little-endian, packed): float temp, humi, illum, eco2, tvoc | uint8 status | uint8 seq | uint16 crc
 *   status bits: 0 DHT22 failed, 1 BH1750 failed, 2 CCS811 failed, 3 CCS811 no new data (value repeated), 7 frame not ready yet
 *   crc: CRC-16/CCITT-FALSE over the first 22 bytes
 *
 * Libraries: Adafruit CCS811, BH1750 (claws), DHT sensor library (Adafruit). Board: ESP32 Dev Module.
 * NOTE: compile and test on hardware before use; this version has not been run on the prototype yet.
 */
#include <Wire.h>
#include <esp_sleep.h>
#include <Adafruit_CCS811.h>
#include <BH1750.h>
#include <DHT.h>

// ------------------------------- configuration -------------------------------
#define DEBUG 0                       // 1: print readings on Serial (115200 baud)

#define SLAVE_ADDRESS   0x08          // address the master uses for this node
#define SLAVE_SDA_PIN   21            // bus 1 (Wire): ESP32 is SLAVE of the master board
#define SLAVE_SCL_PIN   22
#define SENSOR_SDA_PIN  26            // bus 2 (Wire1): ESP32 is MASTER of the sensors
#define SENSOR_SCL_PIN  27
#define WAKE_PIN        GPIO_NUM_4    // master drives HIGH to wake the node
#define DHT_PIN         25
#define DHT_TYPE        DHT22

#define AWAKE_TIMEOUT_MS   3000       // go back to sleep if the master does not read within this time
#define CCS_WAIT_MS        1200       // CCS811 drive mode 1 gives a new result every second

#if DEBUG
  #define LOG(...) Serial.printf(__VA_ARGS__)
#else
  #define LOG(...)
#endif

// ------------------------------- frame -------------------------------
enum : uint8_t {
  ST_DHT_FAIL = 1 << 0,
  ST_BH_FAIL  = 1 << 1,
  ST_CCS_FAIL = 1 << 2,
  ST_CCS_OLD  = 1 << 3,
  ST_NOT_READY = 1 << 7,
};

typedef struct __attribute__((packed)) {
  float temp, humi, illum, eco2, tvoc;
  uint8_t status;
  uint8_t seq;
  uint16_t crc;
} Frame_t;
static_assert(sizeof(Frame_t) == 24, "frame must be 24 bytes");

static Frame_t txFrame;                         // what onRequest sends; only touched under the lock
static portMUX_TYPE frameLock = portMUX_INITIALIZER_UNLOCKED;
static volatile bool frameServed = false;
static uint8_t seqCounter = 0;
static float lastCo2 = NAN, lastTvoc = NAN;

DHT dht(DHT_PIN, DHT_TYPE);
BH1750 lightMeter;
Adafruit_CCS811 ccs;
static bool bhOk = false, ccsOk = false;

// ------------------------------- helpers -------------------------------
static uint16_t crc16(const uint8_t *data, size_t len) {
  uint16_t crc = 0xFFFF;
  while (len--) {
    crc ^= (uint16_t)(*data++) << 8;
    for (int i = 0; i < 8; i++) crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1;
  }
  return crc;
}

// I2C slave callback: must be fast. Only copies the ready frame.
static void onRequestEvent() {
  Frame_t copy;
  portENTER_CRITICAL_ISR(&frameLock);
  copy = txFrame;
  portEXIT_CRITICAL_ISR(&frameLock);
  Wire.write((const uint8_t *)&copy, sizeof(copy));
  if (!(copy.status & ST_NOT_READY)) frameServed = true;
}

static void publish(const Frame_t &f) {
  portENTER_CRITICAL(&frameLock);
  txFrame = f;
  portEXIT_CRITICAL(&frameLock);
}

static void markNotReady() {
  portENTER_CRITICAL(&frameLock);
  txFrame.status |= ST_NOT_READY;
  portEXIT_CRITICAL(&frameLock);
}

// ------------------------------- sensors -------------------------------
static void initSensors() {
  dht.begin();
  Wire1.begin(SENSOR_SDA_PIN, SENSOR_SCL_PIN, 400000);
  bhOk = lightMeter.begin(BH1750::ONE_TIME_HIGH_RES_MODE, 0x23, &Wire1);
  ccsOk = ccs.begin(0x5A, &Wire1);
  if (ccsOk) ccs.setDriveMode(CCS811_DRIVE_MODE_1SEC);
  LOG("BH1750 %s, CCS811 %s\n", bhOk ? "ok" : "MISSING", ccsOk ? "ok" : "MISSING");
}

static Frame_t readSensors() {
  Frame_t f;
  f.status = 0;

  // DHT22: one forced read, then both values from it
  bool dhtOk = dht.read(true);
  f.temp = dhtOk ? dht.readTemperature() : NAN;
  f.humi = dhtOk ? dht.readHumidity() : NAN;
  if (isnan(f.temp) || isnan(f.humi)) {
    f.temp = f.humi = NAN;
    f.status |= ST_DHT_FAIL;
  }

  // BH1750: start a one-time measurement, wait for it, read. Negative values are error codes.
  f.illum = NAN;
  if (bhOk && lightMeter.configure(BH1750::ONE_TIME_HIGH_RES_MODE)) {
    uint32_t t0 = millis();
    while (!lightMeter.measurementReady(true) && millis() - t0 < 250) delay(5);
    float lux = lightMeter.readLightLevel();
    if (lux >= 0) f.illum = lux;
  }
  if (isnan(f.illum)) f.status |= ST_BH_FAIL;

  // CCS811: compensate with DHT22 values, wait for fresh data, check the error flag
  f.eco2 = f.tvoc = NAN;
  if (ccsOk) {
    if (!(f.status & ST_DHT_FAIL)) ccs.setEnvironmentalData(f.humi, f.temp);
    uint32_t t0 = millis();
    while (!ccs.available() && millis() - t0 < CCS_WAIT_MS) delay(20);
    if (ccs.available() && ccs.readData() == 0 && !ccs.checkError()) {
      lastCo2 = ccs.geteCO2();
      lastTvoc = ccs.getTVOC();
      f.eco2 = lastCo2;
      f.tvoc = lastTvoc;
    } else if (!isnan(lastCo2)) {
      f.eco2 = lastCo2;                    // keep the last value but flag it, so the master can decide
      f.tvoc = lastTvoc;
      f.status |= ST_CCS_OLD;
    } else {
      f.status |= ST_CCS_FAIL;
    }
  } else {
    f.status |= ST_CCS_FAIL;
  }

  f.seq = ++seqCounter;
  f.crc = crc16((const uint8_t *)&f, sizeof(f) - sizeof(f.crc));
  LOG("seq %u  T=%.2f C  RH=%.2f %%  E=%.1f lx  eCO2=%.0f ppm  TVOC=%.0f ppb  status=0x%02X\n",
      f.seq, f.temp, f.humi, f.illum, f.eco2, f.tvoc, f.status);
  return f;
}

// ------------------------------- setup / loop -------------------------------
void setup() {
#if DEBUG
  Serial.begin(115200);
#endif
  Frame_t empty = {NAN, NAN, NAN, NAN, NAN, ST_NOT_READY, 0, 0};
  publish(empty);

  pinMode(WAKE_PIN, INPUT_PULLDOWN);
  initSensors();

  Wire.begin((uint8_t)SLAVE_ADDRESS, SLAVE_SDA_PIN, SLAVE_SCL_PIN, 100000);
  Wire.onRequest(onRequestEvent);

  // Wake when the master drives WAKE_PIN high (works from light sleep; I2C state is kept)
  esp_sleep_enable_ext1_wakeup(1ULL << WAKE_PIN, ESP_EXT1_WAKEUP_ANY_HIGH);
  LOG("MMN ready at 0x%02X\n", SLAVE_ADDRESS);
}

void loop() {
  // 1. Fresh cycle: until the new frame is ready, the master gets "not ready" and retries
  markNotReady();
  frameServed = false;
  publish(readSensors());

  // 2. Stay awake until the master has read the frame (or timeout), and while it holds WAKE high
  uint32_t t0 = millis();
  while (!frameServed && millis() - t0 < AWAKE_TIMEOUT_MS) delay(5);
  while (digitalRead(WAKE_PIN) == HIGH && millis() - t0 < AWAKE_TIMEOUT_MS) delay(5);

  // 3. Light sleep until the next request
#if DEBUG
  Serial.flush();
#endif
  esp_light_sleep_start();
}

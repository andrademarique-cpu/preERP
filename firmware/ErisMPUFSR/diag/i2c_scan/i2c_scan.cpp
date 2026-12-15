// I2C diagnostic for the ErisMPUFSR board (Teensy 3.6).
//
// Build/flash with:  pio run -e i2c_scan -t upload   then   pio device monitor
// Go back to the real firmware with:  pio run -e teensy36 -t upload
//
// Why it exists: ErisMPU reports "status -1" for both MPU9250s, which is the
// library's FIRST bus transaction failing (write PWR_MGMT_1, read it back).
// A chip that answers with the wrong WHO_AM_I fails later, at -5. So -1 means
// nothing ACKs at all, and the cause is shared by both chips: pins, pull-ups,
// power or ground. This sketch tells those apart.
//
// 1. Pull-up test: each line in INPUT_PULLDOWN. A real external pull-up
//    (2-10 k) beats the weak internal pull-down -> HIGH. No pull-up -> LOW.
// 2. Hardware scan of all four Teensy 3.6 buses, plus WHO_AM_I at 0x68/0x69.
// 3. Bit-banged probe of 0x68/0x69 on each SDA/SCL pair, in BOTH orders, using
//    the internal pull-ups. Found here but not in (2) -> missing external
//    pull-ups (same order) or SDA/SCL swapped (reversed order).
//    Lines are only ever pulled LOW or released, never driven HIGH.

#include <Arduino.h>
#include <Wire.h>

struct Bus { const char* name; TwoWire* w; uint8_t sda; uint8_t scl; };
static Bus buses[] = {
  {"Wire  (SDA 18, SCL 19)", &Wire,  18, 19},
  {"Wire1 (SDA 38, SCL 37)", &Wire1, 38, 37},
  {"Wire2 (SDA 4,  SCL 3)",  &Wire2,  4,  3},
  {"Wire3 (SDA 56, SCL 57)", &Wire3, 56, 57},
};

// Pairs for the bit-banged probe: every hardware SDA/SCL option on Teensy 3.6.
struct Pair { uint8_t sda; uint8_t scl; };
static const Pair pairs[] = {
  {18,19},{17,16},{34,33},{8,7},{48,47},  // Wire and its alternates
  {38,37},{4,3},{56,57},                  // Wire1, Wire2, Wire3
};

// ---------------------------------------------------------------- pull-ups
static const char* lineLevel(uint8_t pin){
  pinMode(pin, INPUT_PULLDOWN);
  delayMicroseconds(200);
  return digitalRead(pin) ? "HIGH (pull-up present)" : "LOW  (no pull-up / not wired / stuck)";
}

// ---------------------------------------------------------------- bit-bang
static const unsigned HALF_US = 20;   // ~12 kHz, slow enough for internal pull-ups
static inline void rel(uint8_t p){ pinMode(p, INPUT_PULLUP); }
static inline void low(uint8_t p){ pinMode(p, OUTPUT); digitalWrite(p, LOW); }

// Returns true if a device ACKs `addr` (write) with SDA on `sda`, SCL on `scl`.
static bool bbProbe(uint8_t sda, uint8_t scl, uint8_t addr){
  rel(sda); rel(scl); delayMicroseconds(HALF_US*4);
  if (!digitalRead(sda) || !digitalRead(scl)) return false;   // bus not idle
  low(sda); delayMicroseconds(HALF_US);                       // START
  low(scl); delayMicroseconds(HALF_US);
  uint8_t b = (uint8_t)(addr << 1);                           // write bit = 0
  for (int i = 7; i >= 0; i--){
    if (b & (1 << i)) rel(sda); else low(sda);
    delayMicroseconds(HALF_US); rel(scl); delayMicroseconds(HALF_US); low(scl);
  }
  rel(sda); delayMicroseconds(HALF_US);                       // ACK slot
  rel(scl); delayMicroseconds(HALF_US);
  bool ack = (digitalRead(sda) == LOW);
  low(scl); delayMicroseconds(HALF_US);
  low(sda); delayMicroseconds(HALF_US);                       // STOP
  rel(scl); delayMicroseconds(HALF_US);
  rel(sda); delayMicroseconds(HALF_US);
  return ack;
}

// Bit-banged primitives for a full register read (WHO_AM_I on a miswired bus).
static void bbStart(uint8_t sda, uint8_t scl){
  rel(sda); rel(scl); delayMicroseconds(HALF_US);
  low(sda); delayMicroseconds(HALF_US); low(scl); delayMicroseconds(HALF_US);
}
static void bbStop(uint8_t sda, uint8_t scl){
  low(sda); delayMicroseconds(HALF_US); rel(scl); delayMicroseconds(HALF_US);
  rel(sda); delayMicroseconds(HALF_US);
}
static bool bbWrite(uint8_t sda, uint8_t scl, uint8_t b){
  for (int i = 7; i >= 0; i--){
    if (b & (1 << i)) rel(sda); else low(sda);
    delayMicroseconds(HALF_US); rel(scl); delayMicroseconds(HALF_US); low(scl);
  }
  rel(sda); delayMicroseconds(HALF_US); rel(scl); delayMicroseconds(HALF_US);
  bool ack = (digitalRead(sda) == LOW);
  low(scl); delayMicroseconds(HALF_US);
  return ack;
}
static uint8_t bbReadNack(uint8_t sda, uint8_t scl){
  uint8_t v = 0; rel(sda);
  for (int i = 7; i >= 0; i--){
    delayMicroseconds(HALF_US); rel(scl); delayMicroseconds(HALF_US);
    if (digitalRead(sda)) v |= (1 << i);
    low(scl);
  }
  rel(sda); delayMicroseconds(HALF_US); rel(scl); delayMicroseconds(HALF_US); low(scl); // NACK
  return v;
}
// Returns the register value, or -1 if any byte was not ACKed.
static int bbReadReg(uint8_t sda, uint8_t scl, uint8_t addr, uint8_t reg){
  bbStart(sda, scl);
  if (!bbWrite(sda, scl, (uint8_t)(addr << 1)) || !bbWrite(sda, scl, reg)){ bbStop(sda, scl); return -1; }
  // Repeated START: release SDA while SCL is low, raise SCL, then pull SDA.
  rel(sda); delayMicroseconds(HALF_US); bbStart(sda, scl);
  if (!bbWrite(sda, scl, (uint8_t)((addr << 1) | 1))){ bbStop(sda, scl); return -1; }
  uint8_t v = bbReadNack(sda, scl);
  bbStop(sda, scl);
  return v;
}

// ---------------------------------------------------------------- hardware
static int readWhoAmI(TwoWire* w, uint8_t addr){
  w->beginTransmission(addr);
  w->write(0x75);                                   // WHO_AM_I
  if (w->endTransmission(false) != 0) return -1;
  if (w->requestFrom(addr, (uint8_t)1) != 1) return -2;
  return w->read();
}

static const char* whoName(int v){
  switch (v){
    case 0x71: return "MPU9250 (library accepts)";
    case 0x73: return "MPU9255 (library accepts)";
    case 0x70: return "MPU6500 -- NOT a 9250, library returns -5";
    case 0x68: return "MPU6050 -- NOT a 9250, library returns -5";
    case 0x98: return "ICM-20689";
    case 0x12: return "ICM-20602";
    default:   return "unknown part";
  }
}

static void runOnce(){
  Serial.println();
  Serial.println("================ I2C diagnostic ================");

  Serial.println("-- 1. Idle line levels (INPUT_PULLDOWN; HIGH = external pull-up)");
  for (auto& b : buses){
    Serial.printf("  %-24s SDA %-2u: %s\n", b.name, b.sda, lineLevel(b.sda));
    Serial.printf("  %-24s SCL %-2u: %s\n", "",     b.scl, lineLevel(b.scl));
  }

  Serial.println("-- 2. Hardware scan, 100 kHz");
  for (auto& b : buses){
    b.w->begin();
    b.w->setClock(100000);
    int found = 0;
    Serial.printf("  %s:", b.name);
    for (uint8_t a = 1; a < 127; a++){
      b.w->beginTransmission(a);
      if (b.w->endTransmission() == 0){ Serial.printf(" 0x%02X", a); found++; }
    }
    Serial.println(found ? "" : " nothing");
    for (uint8_t a = 0x68; a <= 0x69; a++){
      b.w->beginTransmission(a);
      if (b.w->endTransmission() == 0){
        int v = readWhoAmI(b.w, a);
        Serial.printf("      0x%02X WHO_AM_I = 0x%02X -> %s\n", a, v & 0xFF, v < 0 ? "read failed" : whoName(v));
      }
    }
    b.w->end();
  }

  Serial.println("-- 3. Bit-banged probe of 0x68/0x69 (internal pull-ups), both pin orders");
  for (auto& p : pairs){
    for (int swap = 0; swap < 2; swap++){
      uint8_t sda = swap ? p.scl : p.sda, scl = swap ? p.sda : p.scl;
      bool a68 = bbProbe(sda, scl, 0x68), a69 = bbProbe(sda, scl, 0x69);
      if (a68 || a69)
        Serial.printf("  SDA=%u SCL=%u%s: %s%s\n", sda, scl, swap ? " (REVERSED)" : "",
                      a68 ? "0x68 ACK " : "", a69 ? "0x69 ACK" : "");
      for (uint8_t a = 0x68; a <= 0x69; a++){
        if (!(a == 0x68 ? a68 : a69)) continue;
        int v = bbReadReg(sda, scl, a, 0x75);
        Serial.printf("      0x%02X WHO_AM_I = 0x%02X -> %s\n", a, v & 0xFF, v < 0 ? "read failed" : whoName(v));
      }
    }
    rel(p.sda); rel(p.scl);
  }
  Serial.println("  (pairs with no ACK are not listed)");
  Serial.println("================ repeating in 5 s ================");
}

void setup(){
  Serial.begin(115200);
  uint32_t t = millis();
  while (!Serial && millis() - t < 4000) {}
  delay(500);
}

void loop(){
  runOnce();
  delay(5000);
}

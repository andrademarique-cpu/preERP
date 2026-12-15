#ifndef ERIS_BOARD_H
#define ERIS_BOARD_H

/*
 * Board abstraction for Eris flavors.
 *
 * eris_rtos.h answers "which RTOS am I on"; this header answers "which board am
 * I on" -- the LED pin, the serial baud, how Wire.begin() is spelled, and which
 * physical pin an analog channel lands on.
 *
 * Include it near the top of a flavor's configuration.h:
 *
 *     #include <eris_board.h>
 *
 * Everything here is #ifndef-guarded, so a flavor (or a -D build flag) can
 * override any single value by defining it BEFORE the include.
 *
 * Layering: board-wide facts live here. A flavor's own signals (PIN_SYNC,
 * PIN_IMU_*, ...) stay in its configuration.h, because those are wiring
 * decisions, not board facts.
 */

#include <Arduino.h>

// ---- Stringification -------------------------------------------------
// Was copy-pasted into 18 configuration.h files. Lives here rather than in
// eris_flavor.h because configuration.h includes THIS header and needs these
// macros to build FIRMWARE_INFO.
#ifndef STRINGIFY
#define STRINGIFY(x) #x
#endif
#ifndef TOSTRING
#define TOSTRING(x) STRINGIFY(x)
#endif
// Standard banner: ERIS_FIRMWARE_INFO("ErisServo") -> "v3.0ErisServo by ossip"
#define ERIS_FIRMWARE_INFO(name) TOSTRING(FIRMWARE_VERSION) name " by ossip"

// ============================================================
// Board detection
// ============================================================
#if !defined(ERIS_BOARD_ESP32) && !defined(ERIS_BOARD_TEENSY) && \
    !defined(ERIS_BOARD_NRF52) && !defined(ERIS_BOARD_SAMD)  && \
    !defined(ERIS_BOARD_OTHER)
  #if defined(ESP32) || defined(ARDUINO_ARCH_ESP32)
    #define ERIS_BOARD_ESP32 1
  #elif defined(TEENSYDUINO)
    #define ERIS_BOARD_TEENSY 1
  #elif defined(NRF52_SERIES) || defined(NRF52840_XXAA) || defined(NRF5) || defined(NRF52)
    #define ERIS_BOARD_NRF52 1
  #elif defined(ARDUINO_ARCH_SAMD) || defined(__SAMD21G18A__)
    #define ERIS_BOARD_SAMD 1
  #else
    #define ERIS_BOARD_OTHER 1
  #endif
#endif

// ============================================================
// ESP32
// ============================================================
#if defined(ERIS_BOARD_ESP32)

#ifndef PIN_LED
#define PIN_LED 2              // DevKitC on-board LED. The generic esp32 variant
#endif                         // does not define LED_BUILTIN at all.

#ifndef PIN_I2C_SDA
#define PIN_I2C_SDA 21         // ESP32 routes I2C through the GPIO matrix, so
#endif                         // any free GPIO works -- match your wiring.
#ifndef PIN_I2C_SCL
#define PIN_I2C_SCL 22
#endif
#define ERIS_I2C_BEGIN()  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL)

#ifndef ERIS_SERIAL_BAUD
#define ERIS_SERIAL_BAUD 921600   // USB-UART bridge ceiling. 12 Mbps is Teensy-only
#endif                            // (its CDC link ignores baud entirely).

// --- Analog channels ---------------------------------------------------
// Do NOT use the A0/A1/... aliases in flavor code: the ESP32 variant defines
// A0, A3..A7 and A10..A15 -- there is no A1, A2, A8 or A9 -- so `A1` is a hard
// compile error here while `A10` silently lands on an ADC2 pin that stops
// converting the moment WiFi is on.
//
// ERIS_ADC(n) maps channel n onto ADC1, which is the only unit usable
// alongside WiFi. Six channels, in the canonical devkit header order.
// 36/39/34/35 are input-only pins (perfectly fine for analog input).
#define ERIS_ADC_COUNT 6
#define ERIS_ADC(n) (                       \
      (n) == 0 ? 36 : (n) == 1 ? 39 :       \
      (n) == 2 ? 32 : (n) == 3 ? 33 :       \
      (n) == 4 ? 34 : (n) == 5 ? 35 : -1 )

// --- Pin safety --------------------------------------------------------
// The three ESP32 mistakes that compile and upload cleanly and then simply do
// not work. Use these on any pin a flavor drives or samples; they are constant
// expressions, so they cost nothing at runtime.
//
//   GPIO 6..11  -> wired to the SPI flash. Driving one bricks the boot.
//   GPIO 34..39 -> input only. No output, no pull-up. digitalWrite is a no-op.
//   ADC2 pins   -> analogRead() fails while WiFi is active.
#define ERIS_PIN_IS_FLASH(p)      ((p) >= 6  && (p) <= 11)
#define ERIS_PIN_IS_INPUT_ONLY(p) ((p) >= 34 && (p) <= 39)
#define ERIS_PIN_IS_ADC2(p)                                            \
      ((p) == 0  || (p) == 2  || (p) == 4  || (p) == 12 || (p) == 13 || \
       (p) == 14 || (p) == 15 || (p) == 25 || (p) == 26 || (p) == 27)
// Strapping pins: a pull-up/down here changes boot behaviour. Not fatal, but
// never attach something that holds a level at reset.
#define ERIS_PIN_IS_STRAPPING(p)                                       \
      ((p) == 0 || (p) == 2 || (p) == 5 || (p) == 12 || (p) == 15)

#define ERIS_PIN_ASSERT_OUTPUT(p)                                      \
      static_assert(!ERIS_PIN_IS_FLASH(p),                             \
        "GPIO " #p " is wired to the SPI flash -- the board will not boot"); \
      static_assert(!ERIS_PIN_IS_INPUT_ONLY(p),                        \
        "GPIO " #p " is input-only on ESP32 -- it cannot drive an output")

#define ERIS_PIN_ASSERT_ADC1(p)                                        \
      static_assert(!ERIS_PIN_IS_ADC2(p),                              \
        "GPIO " #p " is on ADC2 -- analogRead() stops working when WiFi is on; " \
        "use ERIS_ADC(n)")

// ============================================================
// Teensy 3.x / 4.x
// ============================================================
#elif defined(ERIS_BOARD_TEENSY)

#ifndef PIN_LED
#define PIN_LED 13             // classic Arduino LED
#endif
// Teensy pins I2C in hardware -- nothing to pass. Use Wire.setSDA()/setSCL()
// before the bus is brought up to select an alternate pair.
#define ERIS_I2C_BEGIN()  Wire.begin()
#ifndef ERIS_SERIAL_BAUD
#define ERIS_SERIAL_BAUD 115200   // USB CDC ignores the value
#endif

#define ERIS_ADC_COUNT 10
#define ERIS_ADC(n) (                       \
      (n) == 0 ? A0 : (n) == 1 ? A1 :       \
      (n) == 2 ? A2 : (n) == 3 ? A3 :       \
      (n) == 4 ? A4 : (n) == 5 ? A5 :       \
      (n) == 6 ? A6 : (n) == 7 ? A7 :       \
      (n) == 8 ? A8 : (n) == 9 ? A9 : -1 )

// ============================================================
// Everything else (nRF52, SAMD21, ...)
// ============================================================
#else

#ifndef PIN_LED
#define PIN_LED LED_BUILTIN
#endif
#define ERIS_I2C_BEGIN()  Wire.begin()
#ifndef ERIS_SERIAL_BAUD
#define ERIS_SERIAL_BAUD 115200
#endif

#define ERIS_ADC_COUNT 6
#define ERIS_ADC(n) (                       \
      (n) == 0 ? A0 : (n) == 1 ? A1 :       \
      (n) == 2 ? A2 : (n) == 3 ? A3 :       \
      (n) == 4 ? A4 : (n) == 5 ? A5 : -1 )

#endif

// ============================================================
// No-op the ESP32 pin checks everywhere else, so flavor code can call them
// unconditionally without an #ifdef around every use.
// ============================================================
#ifndef ERIS_PIN_ASSERT_OUTPUT
#define ERIS_PIN_ASSERT_OUTPUT(p)  static_assert(true, "")
#endif
#ifndef ERIS_PIN_ASSERT_ADC1
#define ERIS_PIN_ASSERT_ADC1(p)    static_assert(true, "")
#endif

#endif // ERIS_BOARD_H

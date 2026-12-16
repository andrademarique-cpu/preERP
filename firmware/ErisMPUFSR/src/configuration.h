#ifndef CONFIGURATION_H
#define CONFIGURATION_H


#include <Arduino.h>
#include <eris_board.h>   // board detection + PIN_LED / ERIS_ADC / STRINGIFY

#define FIRMWARE_VERSION "v3.0" 
#define MAXSTRCMP 5 // Maximum length for string comparison

/* Global configuration such as pins, rates etc */

/***********************************************/

////////////////////////////////////////////////
/// LED 
/// (classic arduino led)
/// 
#ifndef PIN_LED
#define PIN_LED 13   //(Already defined in Arduino.h)
#endif

#define PIN_LED_R 28 //

/////////// MEMORY CONFIGURATION
#define TXBUFFERSIZE 16 // Default size for transmision buffer for streaming
#define STRBUFFERSIZE 64

///////////////////////////////////////////////////
///
///  IMU CONFIGURATION
#define IMU_TXBUFFERSIZE 10
#define IMU_COUNT 2            // MPU9250s on the bus: 0x68 and 0x69
// Integer Hz, and it must divide 1000 evenly -- ERIS_SENSOR_MULTI static_asserts
// this, because the period has to land on a whole scheduler tick. 250 -> 4 ms.
#define IMU_FREQUENCY_HZ 250

///////////////////////////////////////////////////
///
///  FSR CONFIGURATION (FSR402, bare sensor in a voltage divider)
///
///     3V3 --[ FSR402 ]--+-- PIN_FSR (Teensy pin 14 = A0)
///                       |
///                       +--[ FSR_R_FIXED ]-- GND
///
///  V = VREF * R_FIXED / (R_FSR + R_FIXED)  ->  R_FSR = R_FIXED * (VREF - V) / V
///  No force: R_FSR > 1 MOhm, V ~ 0. Pressing raises V toward VREF.
///
///  The firmware streams V only (FSR.v_mv, millivolts) -- the raw measurement.
///  Resistance and force are computed on the host, so a wrong R_FIXED or a new
///  calibration never invalidates a recording. Same quantity and unit as the
///  V_mV column of preERP/electronics/FSR/fsr-bench-*_cell1kg.csv, which was
///  measured with this same divider (10 kOhm, 3.3 V, FSR on the high side).
///
///  Ratiometric: the FSR is fed from the same 3.3 V the ADC uses as reference,
///  so R_FSR computed with the nominal FSR_VREF_MV below is exact even if the
///  rail is not exactly 3.300 V. Use the same constant on the host.
///  Teensy 3.6 pins are NOT 5 V tolerant: never feed the divider from 5 V.
#define PIN_FSR ERIS_ADC(0)        // A0 = pin 14
#define FSR_VREF_MV 3300.0f        // divider supply = ADC reference, mV
#define FSR_R_FIXED 10000.0f       // ohms, resistor from PIN_FSR to GND
#define FSR_ADC_BITS 12            // 0.8 mV per count at 3.3 V
#define FSR_COUNTS_FS ((1 << FSR_ADC_BITS) - 1)
#define FSR_OVERSAMPLE 16          // analogRead()s averaged per sample
// Same rate as the IMUs. The contact rate matters more than its noise for the
// EKF (preERP CLAUDE.md, measure_penetration.py: 20 Hz -> 10.97 mm, 60 Hz -> 0.80 mm).
#define FSR_FREQUENCY_HZ 250
#define FSR_TXBUFFERSIZE 10
#define FSR_BASELINE_MS 2000       // FSRBASE: how long to sample the untouched sensor

// DEBUGGING FLAGS
#define DEBUG true

#define FIRMWARE_INFO TOSTRING(FIRMWARE_VERSION) "Eris by ossip"

#endif

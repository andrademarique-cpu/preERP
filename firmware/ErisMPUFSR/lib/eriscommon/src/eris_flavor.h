#ifndef ERIS_FLAVOR_H
#define ERIS_FLAVOR_H

/*
 * The common preamble every Eris flavor's Eris.h used to spell out by hand.
 *
 * Include it from a flavor's Eris.h, after "configuration.h":
 *
 *     #include "configuration.h"
 *     #include <eris_flavor.h>
 *     #include "customtypes.h"     // the flavor's own types
 *
 * It brings in, in the order that matters:
 *   1. eris_rtos.h   -- runs the RTOS auto-detection FIRST, so ERIS_USE_* are
 *                       defined before anything tests them. Getting this order
 *                       wrong is what made every flavor #include <ChRt.h>
 *                       unconditionally and fail to build on ESP32.
 *   2. ChRt.h        -- only on ChibiOS targets, where including it is also what
 *                       tells the Arduino build system to link ChRt. Cores that
 *                       ship their own FreeRTOS (nRF52, ESP32) must never see it.
 *   3. Arduino.h, eriscommon.h, eris_streaming.h
 *
 * A flavor adds only what is genuinely its own afterwards (eris_sd.h, drivers,
 * its externs).
 */

#include <eris_rtos.h>

#ifdef ERIS_USE_CHIBIOS
#include <ChRt.h>
#endif

#include <Arduino.h>
#include <eriscommon.h>
#include <eris_streaming.h>

// STRINGIFY / TOSTRING live in eris_board.h, which configuration.h includes
// before FIRMWARE_INFO is built -- this header is included too late for that.

// ---- Buffer-size defaults -------------------------------------------
// Identical in most flavors; a flavor overrides by defining before this point.
#ifndef TXBUFFERSIZE
#define TXBUFFERSIZE 16    // samples per streaming transmit buffer
#endif
#ifndef STRBUFFERSIZE
#define STRBUFFERSIZE ERIS_STRBUFFER_SIZE   // matches the shared scratch buffer
#endif

// `strbuffer` itself is declared in eriscommon.h and defined once in
// eriscommon.cpp -- flavors must NOT re-declare or re-define it.

#endif // ERIS_FLAVOR_H

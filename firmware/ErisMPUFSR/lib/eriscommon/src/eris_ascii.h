#ifndef ERIS_ASCII_H
#define ERIS_ASCII_H

#include <Arduino.h>
#include "eris_descriptor.h"

/*
 * ASCII output mode.
 *
 * Eris's wire format is COBS-framed binary, which is right for logging and for
 * the Python driver but means you cannot see anything without a host program.
 * ASCII mode renders each sample as
 *
 *     IMU_0.ax:1.23,IMU_0.ay:4.56,IMU_0.az:9.79,IMU_1.ax:0.11
 *
 * one line per streaming tick. That single format serves three readers at once:
 *
 *   - Arduino Serial Plotter parses `label:value` pairs and labels the legend,
 *     so signals plot themselves with no setup.
 *   - Serial Monitor shows it as readable text.
 *   - A student's script gets it with line.split(',').
 *
 * Field names come from the type's ERIS_DESCRIBE descriptor, so this is written
 * once rather than per flavor. A type with no descriptor emits nothing in ASCII
 * mode -- describe it (see eris_descriptor.h) to make it visible.
 *
 * ---------------------------------------------------------------------------
 * ASCII MODE IS A MONITOR, NOT A LOG.
 *
 * Two deliberate differences from binary mode:
 *
 *  - Only the newest sample per feature per tick is printed. The rest are still
 *    drained from the buffer (so it does not overflow) but not rendered. At
 *    250 Hz into a 20 Hz monitor there is nowhere else for them to go.
 *  - The streaming thread ticks slower (ERIS_ASCII_PERIOD_MS, 50 ms = 20 Hz).
 *    250 lines/second is unreadable in Serial Monitor and overruns the Plotter.
 *
 * If you need every sample, use binary mode and the Python driver. Do not use
 * ASCII mode for data you intend to keep.
 * ---------------------------------------------------------------------------
 */

#ifndef ERIS_ASCII_PERIOD_MS
#define ERIS_ASCII_PERIOD_MS 50      // 20 Hz: readable, and the Plotter keeps up
#endif

#ifndef ERIS_ASCII_DECIMALS
#define ERIS_ASCII_DECIMALS 3
#endif

namespace ErisAscii {

// NB: the enumerators are NOT named BIN/ASCII. Arduino's Print.h defines BIN
// as a macro (for Serial.print(x, BIN)), so `BIN = 0` expands to `2 = 0` and
// the header fails to parse. The S_MODE command still spells them BIN/ASCII.
enum Mode : uint8_t { Binary = 0, Text = 1 };

// Current output mode. Defaults to Binary so every existing flavor and the Python
// driver behave exactly as before unless something opts in.
Mode        getMode(void);
void        setMode(Mode m);
inline bool isAscii(void) { return getMode() == Text; }

// Timestamps are excluded from ASCII output by default: a monotonically rising
// trace wrecks the Serial Plotter's autoscale and flattens every real signal.
// Turn it on when you are logging text rather than looking at a plot.
void setIncludeTime(bool on);
bool includeTime(void);

// One line per streaming tick. frameBegin() resets the field separator state,
// frameEnd() terminates the line if anything was written to it.
void frameBegin(void);
void frameEnd(void);

// ---- Schema reporting (the DESC command) -----------------------------------
/*
 * DESC makes the firmware describe its own wire format, so the host driver does
 * not have to hard-code each flavor's struct layout.
 *
 * The description is emitted through the SAME StreamSamples() calls that emit
 * data, walking the SAME selected-feature list in the SAME order. That is the
 * point: the schema cannot drift from the bytes, and the field order the host
 * reads back is exactly the order the D packet concatenates.
 *
 * One TEXT packet per feature, then a terminator:
 *
 *     DESC IMU_0 timestamp:f32:t,ax:f32,ay:f32,az:f32,wx:f32,wy:f32,wz:f32
 *     DESC IMU_1 timestamp:f32:t,ax:f32,...
 *     DESC END
 *
 * Role suffix: ":t" time, ":m" meta, ":p" padding, absent for a plain signal.
 * Unlike ASCII output, DESC lists EVERY field including time and padding --
 * it describes the binary layout, not the plot.
 */
#ifndef ERIS_DESC_LINE_MAX
#define ERIS_DESC_LINE_MAX 256
#endif

void beginDescribe(void);
void endDescribe(void);      // emits "DESC END"
bool describing(void);

// Emit one feature's schema as a TEXT packet. Called from StreamSamples when
// describing, so it is never out of step with what the binary path sends.
void printSchema(const ErisSchema & schema, const char * feature);

// Render one sample. `feature` prefixes every field name (e.g. "IMU_0" gives
// "IMU_0.ax") so two devices of the same type stay distinguishable in the
// Plotter legend; pass nullptr for no prefix. Does nothing for an undescribed
// type (schema.count == 0).
void printSample(Stream & out, const void * sample, const ErisSchema & schema,
                 const char * feature);

} // namespace ErisAscii

#endif // ERIS_ASCII_H

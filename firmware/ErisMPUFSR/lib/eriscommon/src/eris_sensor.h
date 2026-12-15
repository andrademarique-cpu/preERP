#ifndef ERIS_SENSOR_H
#define ERIS_SENSOR_H

#include <Arduino.h>
#include "eris_rtos.h"
#include "eriscommon.h"
#include "buffers.h"
#include "eris_descriptor.h"

/*
 * ERIS_SENSOR -- the periodic-poll sensor, written as one declaration.
 *
 * Most Eris sensors do the same thing: wake on a fixed period, read a device,
 * timestamp the reading, push it into an ErisBuffer. Writing that by hand means
 * getting a buffer, a working area, a stack tier, a thread priority, an
 * absolute-deadline loop and a timestamp expression right -- every time, in
 * every flavor. This declares all of it:
 *
 *     ERIS_SENSOR(Force, ForceSample_t, 250) {
 *       s.fx = readX();
 *       s.fy = readY();
 *       s.fz = readZ();
 *       return true;                 // false = skip this tick, append nothing
 *     }
 *
 * and generates `Force::buffer`, `Force::start()`, and a thread polling at
 * 250 Hz. Call `Force::start()` from the flavor's start(). The sample struct
 * must have a `float timestamp` field; the macro fills it in.
 *
 * Returning false is how an absent or not-yet-ready device is handled: nothing
 * is appended and the tick costs nothing.
 *
 * ---------------------------------------------------------------------------
 * WHEN NOT TO USE THIS
 *
 * ERIS_SENSOR is for fixed-rate polling and nothing else. Do not reach for it,
 * or try to bend it, if the acquisition is:
 *
 *   - interrupt-driven (a DRDY/INT line says when data is ready) -- ADS1299
 *     and ADS131 work this way,
 *   - DMA or burst driven,
 *   - multi-rate inside one device, or
 *   - gated on something other than time.
 *
 * Those are normal Eris code: declare your own ErisBuffer, your own thread with
 * ERIS_THREAD_WA / ERIS_THREAD_FUNC / eris_thread_create, and append to the
 * buffer from wherever the data actually arrives. Every other Eris tool still
 * applies -- the buffer, the streaming templates, the packet layer, the error
 * handler. Only the polling loop is missing, because your data is not polled.
 * See ErisADS1299 for a worked interrupt-driven example.
 * ---------------------------------------------------------------------------
 */

// Milliseconds since t0, the timestamp convention every Eris flavor uses.
static inline float erisNowMs(void) {
    return ((float)(micros() - t0)) / 1000.0f;
}

// Rates must divide 1000 evenly so the period is a whole number of scheduler
// ticks. 1000, 500, 250, 200, 125, 100, 50, 40, 25, 20, 10, 5, 2, 1 all work.
#define ERIS_RATE_CHECK(Name, HZ)                                              \
    static_assert((HZ) > 0 && (1000 % (HZ)) == 0,                              \
        "ERIS_SENSOR(" #Name "): rate must be a positive divisor of 1000 Hz "  \
        "(1000, 500, 250, 200, 125, 100, 50, 40, 25, 20, 10, 5, 2, 1). "       \
        "Other rates do not land on a whole scheduler tick.");

// ---------------------------------------------------------------------------
// Single-device sensor
// ---------------------------------------------------------------------------
#define ERIS_SENSOR_EX(Name, T, HZ, STACK, PRIO)                               \
    namespace Name {                                                           \
        ERIS_RATE_CHECK(Name, HZ)                                              \
        bool sample(T & s);                                                    \
        ErisBuffer<T> buffer;                                                  \
        static const uint32_t erisPeriodMs = 1000u / (HZ);                     \
        ERIS_THREAD_WA(erisWa, STACK);                                         \
        ERIS_THREAD_FUNC(erisThread) {                                         \
            (void)arg;                                                         \
            eris_systime_t next = eris_get_time();                             \
            while (1) {                                                        \
                next += ERIS_MS_TO_TICKS(erisPeriodMs);                        \
                T s;                                                           \
                s.timestamp = erisNowMs();                                     \
                if (sample(s)) buffer.append(s);                               \
                eris_sleep_until(&next);                                       \
            }                                                                  \
        }                                                                      \
        void start(void) {                                                     \
            buffer.init();                                                     \
            eris_thread_create(erisWa, STACK, PRIO, erisThread, NULL);         \
        }                                                                      \
    }                                                                          \
    bool Name::sample(T & s)

#define ERIS_SENSOR(Name, T, HZ)                                               \
    ERIS_SENSOR_EX(Name, T, HZ, ERIS_STACK_MEDIUM, ERIS_NORMAL_PRIORITY + 1)

// ---------------------------------------------------------------------------
// Multi-device sensor: N devices on one bus, read by ONE thread
// ---------------------------------------------------------------------------
/*
 * Generates `Name::buffer[N]` and calls sample(s, ch) once per channel per
 * tick. All channels in a tick share one timestamp, because they are one tick.
 *
 * One thread rather than N is deliberate. Devices on a shared bus must have a
 * single owner -- two threads driving Wire without a mutex corrupt each other's
 * transactions (lessons_learned.md, single-owner I2C). Polling them in sequence
 * from one thread is both simpler and correct.
 *
 *     ERIS_SENSOR_MULTI(IMU, IMUSample_t, 250, 2) {
 *       if (!ok[ch]) return false;
 *       dev[ch].readSensor();
 *       s.ax = dev[ch].getAccelX_mss();
 *       ...
 *       return true;
 *     }
 */
#define ERIS_SENSOR_MULTI_EX(Name, T, HZ, N, STACK, PRIO)                      \
    namespace Name {                                                           \
        ERIS_RATE_CHECK(Name, HZ)                                              \
        bool sample(T & s, uint8_t ch);                                        \
        ErisBuffer<T> buffer[N];                                               \
        static const uint8_t  erisChannels = (N);                              \
        static const uint32_t erisPeriodMs = 1000u / (HZ);                     \
        ERIS_THREAD_WA(erisWa, STACK);                                         \
        ERIS_THREAD_FUNC(erisThread) {                                         \
            (void)arg;                                                         \
            eris_systime_t next = eris_get_time();                             \
            while (1) {                                                        \
                next += ERIS_MS_TO_TICKS(erisPeriodMs);                        \
                float ts = erisNowMs();                                        \
                for (uint8_t ch = 0; ch < erisChannels; ch++) {                \
                    T s;                                                       \
                    s.timestamp = ts;                                          \
                    if (sample(s, ch)) buffer[ch].append(s);                   \
                }                                                              \
                eris_sleep_until(&next);                                       \
            }                                                                  \
        }                                                                      \
        void start(void) {                                                     \
            for (uint8_t ch = 0; ch < erisChannels; ch++) buffer[ch].init();   \
            eris_thread_create(erisWa, STACK, PRIO, erisThread, NULL);         \
        }                                                                      \
    }                                                                          \
    bool Name::sample(T & s, uint8_t ch)

#define ERIS_SENSOR_MULTI(Name, T, HZ, N)                                      \
    ERIS_SENSOR_MULTI_EX(Name, T, HZ, N, ERIS_STACK_MEDIUM,                    \
                         ERIS_NORMAL_PRIORITY + 1)

#endif // ERIS_SENSOR_H

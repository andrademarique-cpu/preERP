#ifndef ERIS_RTOS_H
#define ERIS_RTOS_H

/*
 * RTOS Abstraction Layer for Eris
 *
 * Provides a common interface for RTOS primitives used by the eriscommon
 * shared library and firmware flavors. This allows all Eris code to compile
 * against both ChibiOS and FreeRTOS without source changes.
 *
 * Detection is automatic based on which RTOS headers are available.
 * Manual override: define ERIS_USE_CHIBIOS or ERIS_USE_FREERTOS before
 * including this header.
 */

// ============================================================
// RTOS Auto-Detection
// ============================================================
// NRF52 cores always ship FreeRTOS and link it — using ChRt on
// these boards causes SVC_Handler conflicts. Force FreeRTOS.
// ESP32 (arduino-esp32) ships ESP-IDF's SMP FreeRTOS inside the core and always
// links it. Detect it before the __has_include probes: ChRt is Cortex-M only, so
// a ChRt copy sitting in the user's libraries folder must not win here. Note the
// IDF header is <freertos/FreeRTOS.h>, so the bare <FreeRTOS.h> probe below never
// matches on ESP32 anyway.
#if defined(ESP32) || defined(ARDUINO_ARCH_ESP32)
  #define ERIS_ESP32 1
#endif

#if !defined(ERIS_USE_CHIBIOS) && !defined(ERIS_USE_FREERTOS)
  #if defined(NRF5) || defined(NRF52840_XXAA) || defined(NRF52)
    #define ERIS_USE_FREERTOS
  #elif defined(ERIS_ESP32)
    #define ERIS_USE_FREERTOS
  #elif defined(ESP8266) || defined(ARDUINO_ARCH_ESP8266)
    #error "ESP8266 is not supported: its Arduino core is bare-metal (no RTOS). Eris needs an RTOS. Use an ESP32-family board."
  //
  // --- Boards whose RTOS ships as a separate Arduino library ---------------
  // These MUST come before the __has_include() probes below, and they MUST use
  // a literal #include rather than a probe.
  //
  // The Arduino builder discovers libraries by preprocessing the sketch,
  // catching "fatal error: X.h: No such file or directory", mapping X.h to a
  // library, adding its src/ to the include path, and retrying. __has_include()
  // never raises that error -- it just evaluates to 0 -- so a probe can never
  // *discover* a library that is not already on the path. Probing for <ChRt.h>
  // therefore fails on the first pass, detection falls through to the #error
  // below, and the build dies before the builder ever learns it needs ChRt.
  //
  // Keying off a core-supplied -D macro (TEENSYDUINO, ARDUINO_ARCH_SAMD) works
  // because those are on the command line from the very first pass. The literal
  // include then produces the error the builder is waiting for.
  //
  // (PlatformIO resolves lib_deps up front, so it never depended on this; only
  // the Arduino IDE/CLI path did.)
  #elif defined(TEENSYDUINO)
    #include <ChRt.h>                    // literal: makes the builder add ChRt
    #define ERIS_USE_CHIBIOS
  #elif defined(ARDUINO_ARCH_SAMD)
    #include <Seeed_Arduino_FreeRTOS.h>  // literal: makes the builder add it
    #define ERIS_USE_FREERTOS
  //
  // --- Fallback probes ------------------------------------------------------
  // Reached only on boards not named above. These work when the library is
  // already on the include path (PlatformIO, or a core that bundles it).
  #elif __has_include(<ChRt.h>)
    #define ERIS_USE_CHIBIOS
  #elif __has_include(<Arduino_FreeRTOS.h>)
    #define ERIS_USE_FREERTOS
  #elif __has_include(<Seeed_Arduino_FreeRTOS.h>)
    #define ERIS_USE_FREERTOS
  #elif __has_include(<STM32FreeRTOS.h>)
    #define ERIS_USE_FREERTOS
  #elif __has_include(<FreeRTOS.h>)
    #define ERIS_USE_FREERTOS
  #else
    #error "No supported RTOS detected. Install ChRt or FreeRTOS, or define ERIS_USE_CHIBIOS / ERIS_USE_FREERTOS."
  #endif
#endif

// ============================================================
// ChibiOS Implementation
// ============================================================
#ifdef ERIS_USE_CHIBIOS

#include <ChRt.h>

// --- Types ---
typedef msg_t                eris_msg_t;
typedef mailbox_t            eris_mailbox_t;
typedef thread_t*            eris_thread_ref_t;
typedef binary_semaphore_t   eris_binary_sem_t;
typedef mutex_t              eris_mutex_t;
typedef systime_t            eris_systime_t;

// --- Constants ---
#define ERIS_MSG_OK             MSG_OK
#define ERIS_MSG_TIMEOUT        MSG_TIMEOUT
#define ERIS_NORMAL_PRIORITY    NORMALPRIO
#define ERIS_TIME_IMMEDIATE     TIME_MS2I(TIME_IMMEDIATE)
#define ERIS_MS_TO_TICKS(ms)    TIME_MS2I(ms)

// --- Stack size tiers (bytes) ---
// Use these instead of magic numbers so flavors work on both RTOSes.
// ChibiOS on Cortex-M4F (Teensy): HW FPU, low context-switch overhead.
#define ERIS_STACK_TINY     32    // sleep-only threads (heartbeat)
#define ERIS_STACK_SMALL   128    // light work, digital I/O
#define ERIS_STACK_MEDIUM  256    // float math, analogRead
#define ERIS_STACK_LARGE  1024    // serial parsing, sprintf, string ops

// --- Critical sections ---
#define ERIS_CRITICAL_ENTER()   chSysLockFromISR()
#define ERIS_CRITICAL_EXIT()    chSysUnlockFromISR()

// --- Scheduler ---
#define eris_scheduler_start(fn)  chBegin(fn)

// --- Run: start the scheduler from setup() ---
// chBegin() never returns; the while(1) is an unreachable safety net so a
// flavor's setup() never falls through to loop() before the RTOS is up.
#define ERIS_RUN(fn)  do { eris_scheduler_start(fn); while (1) {} } while (0)

// --- Thread sleep ---
#define eris_sleep_ms(ms)         chThdSleepMilliseconds(ms)

// LOCAL PATCH (ErisMPUFSR, 2026-12-07) -- not in upstream ArduinoLibraries e5c9073.
//
// chThdSleepUntil(t) sleeps for (t - now) computed UNSIGNED. If the thread is
// late -- `t` already in the past because a higher-priority thread held the
// CPU for more than one period -- that wraps to ~2^32 ticks: at this port's
// 1 kHz tick, a 49.7-day sleep. Every ERIS_SENSOR thread died that way on its
// first overrun: buffers empty with missed:0, the stream silent, the last
// reading frozen. Triggers seen on a Teensy 3.6: INITIMU (serial thread, +2,
// dozens of 10 ms register writes) and the stream thread (+3) blocking on USB
// writes nobody reads.
//
// A deadline more than half the counter range "ahead" is really behind us:
// resync to now and return without sleeping. The ticks that were missed are
// dropped, not replayed in a burst, so the sample spacing stays ~one period.
static inline void eris_sleep_until(systime_t *next) {
    chSysLock();
    systime_t now = chVTGetSystemTimeX();
    sysinterval_t left = chTimeDiffX(now, *next);
    const sysinterval_t half = (sysinterval_t)1 << (sizeof(sysinterval_t) * 8 - 1);
    if (left >= half) {            // deadline already passed
        *next = now;
        chSysUnlock();
        return;
    }
    if (left > (sysinterval_t)0) chThdSleepS(left);
    chSysUnlock();
}

static inline systime_t eris_get_time(void) {
    return chVTGetSystemTimeX();
}

// --- Mailbox operations ---
#define eris_mb_init(mb, buf, size)       chMBObjectInit(mb, buf, size)
#define eris_mb_post_i(mb, msg)           chMBPostI(mb, msg)
#define eris_mb_fetch_i(mb, msgp)         chMBFetchI(mb, msgp)
#define eris_mb_free_count_i(mb)          chMBGetFreeCountI(mb)
#define eris_mb_used_count_i(mb)          chMBGetUsedCountI(mb)
#define eris_mb_reset_i(mb)               chMBResetI(mb)
#define eris_mb_resume(mb)                chMBResumeX(mb)

// --- Thread creation ---
#define ERIS_THREAD_WA(name, size)        static THD_WORKING_AREA(name, size)
#define ERIS_THREAD_FUNC(name)            static THD_FUNCTION(name, arg)

#define eris_thread_create(wa_name, stack_bytes, prio, func, arg_val) \
    chThdCreateStatic(wa_name, sizeof(wa_name), prio, func, arg_val)

// --- Thread suspend/resume (used by error.cpp) ---
static inline eris_msg_t eris_thread_suspend(eris_thread_ref_t *ref) {
    return chThdSuspendS(ref);
}

static inline void eris_thread_resume_i(eris_thread_ref_t *ref, eris_msg_t msg) {
    chThdResumeI(ref, msg);
}

// --- Binary semaphore ---
#define eris_bsem_init(sem, state)               chBSemObjectInit(sem, state)
#define eris_bsem_wait_timeout(sem, ticks)        chBSemWaitTimeout(sem, ticks)
#define eris_bsem_signal(sem)                    chBSemSignal(sem)
#define eris_bsem_signal_i(sem)                  chBSemSignalI(sem)
#define eris_bsem_reset(sem, state)              chBSemReset(sem, state)

// --- Mutex ---
#define eris_mutex_init(mtx)      chMtxObjectInit(mtx)
#define eris_mutex_lock(mtx)      chMtxLock(mtx)
#define eris_mutex_unlock(mtx)    chMtxUnlock(mtx)

#endif // ERIS_USE_CHIBIOS


// ============================================================
// FreeRTOS Implementation
// ============================================================
#ifdef ERIS_USE_FREERTOS

#include <limits.h>

#ifdef ERIS_ESP32
  // ESP-IDF keeps the kernel headers under a freertos/ prefix.
  #include <freertos/FreeRTOS.h>
  #include <freertos/task.h>
  #include <freertos/queue.h>
  #include <freertos/semphr.h>
  // xTaskCreatePinnedToCore lives in idf_additions.h. FreeRTOS.h pulls that in
  // implicitly, but only under ESP_PLATFORM and only "for compatibility
  // reasons" -- IDF's own comment schedules the implicit include for removal in
  // v6.0. Include it explicitly so the port does not depend on that crutch.
  #if __has_include(<freertos/idf_additions.h>)
    #include <freertos/idf_additions.h>
  #endif
#else
  #if __has_include(<Arduino_FreeRTOS.h>)
    #include <Arduino_FreeRTOS.h>
  #elif __has_include(<Seeed_Arduino_FreeRTOS.h>)
    #include <Seeed_Arduino_FreeRTOS.h>
  #elif __has_include(<STM32FreeRTOS.h>)
    #include <STM32FreeRTOS.h>
  #else
    #include <FreeRTOS.h>
  #endif
  #include <queue.h>
  #include <task.h>
  #include <semphr.h>
#endif

// --- Types ---
typedef uintptr_t            eris_msg_t;
typedef QueueHandle_t        eris_mailbox_t;
typedef TaskHandle_t         eris_thread_ref_t;
typedef SemaphoreHandle_t    eris_binary_sem_t;
typedef SemaphoreHandle_t    eris_mutex_t;
typedef TickType_t           eris_systime_t;

// --- Constants ---
#define ERIS_MSG_OK             pdPASS
#define ERIS_MSG_TIMEOUT        pdFAIL
#define ERIS_NORMAL_PRIORITY    (tskIDLE_PRIORITY + 1)
#define ERIS_TIME_IMMEDIATE     0
#define ERIS_MS_TO_TICKS(ms)    pdMS_TO_TICKS(ms)

// --- Stack size tiers (bytes) ---
// Use these instead of magic numbers so flavors work on both RTOSes.
#if defined(ERIS_ESP32)
// ESP32 (Xtensa LX6/LX7 or RISC-V): on ESP-IDF the xTaskCreate stack argument is
// in BYTES, not words -- these tiers are passed through unscaled (see
// eris_thread_create below). IDF's own minimum is ~768 B and anything touching
// printf/float formatting needs a few KB, so these run much larger than the
// Cortex-M tiers. With ~320 KB of RAM the headroom is affordable.
#define ERIS_STACK_TINY   1024    // sleep-only threads (heartbeat)
#define ERIS_STACK_SMALL  2048    // light work, digital I/O, error handling
#define ERIS_STACK_MEDIUM 3072    // float math, analogRead, I2C
#define ERIS_STACK_LARGE  4096    // serial parsing, sprintf, float print, I2C
#elif defined(NRF52_SERIES) || defined(NRF52840_XXAA) || defined(NRF5) || defined(NRF52)
// nRF52840: Cortex-M4F with HW FPU (deeper saved context) and 256 KB RAM to
// spare. Command handlers that do float printf + I2C inside the serial-reader
// thread need generous headroom — a 1 KB stack overflows into the heap and
// corrupts the (heap-allocated) SerialCommand command list. Be generous.
#define ERIS_STACK_TINY    256    // sleep-only threads (heartbeat)
#define ERIS_STACK_SMALL   512    // light work, digital I/O, error handling
#define ERIS_STACK_MEDIUM 1024    // float math, analogRead, I2C
#define ERIS_STACK_LARGE  2048    // serial parsing, sprintf, float print, I2C
#else
// FreeRTOS on Cortex-M0+ (SAMD21, etc.): no HW FPU, RAM-constrained — keep tight.
#define ERIS_STACK_TINY    256    // sleep-only threads (heartbeat)
#define ERIS_STACK_SMALL   512    // light work, digital I/O, error handling
#define ERIS_STACK_MEDIUM  512    // float math, analogRead
#define ERIS_STACK_LARGE  1024    // serial parsing, sprintf, string ops
#endif

// --- Critical sections ---
#ifdef ERIS_ESP32
// ESP-IDF's FreeRTOS is SMP: taskENTER_CRITICAL() takes a spinlock argument and
// will not compile bare. Eris uses one global recursive spinlock so a critical
// section means the same thing it does on the single-core ports.
// portENTER_CRITICAL_SAFE picks the ISR or task variant automatically, which
// matters because ErisBuffer::append() is called from both contexts.
extern portMUX_TYPE erisCriticalMux;   // defined in eris_freertos_hooks.cpp
#define ERIS_CRITICAL_ENTER()   portENTER_CRITICAL_SAFE(&erisCriticalMux)
#define ERIS_CRITICAL_EXIT()    portEXIT_CRITICAL_SAFE(&erisCriticalMux)
#else
#define ERIS_CRITICAL_ENTER()   taskENTER_CRITICAL()
#define ERIS_CRITICAL_EXIT()    taskEXIT_CRITICAL()
#endif

// --- Scheduler ---
// On nRF52, FreeRTOS is already running when setup() is called.
// Calling vTaskStartScheduler() again is harmless (returns immediately),
// but we must avoid blocking the loop task forever since other Eris
// threads run at the same priority.
#if defined(NRF52_SERIES) || defined(NRF52840_XXAA) || defined(NRF5) || defined(NRF52) || defined(ERIS_ESP32)
// ESP32 is the same story as nRF52: the scheduler is already running by the time
// setup() is called (Arduino itself runs in a FreeRTOS task), so just call fn()
// and let setup() return. Never spin here -- loopTask shares priority with the
// Eris threads and spinning would starve them and the idle task feeding the WDT.
#define eris_scheduler_start(fn)  (fn())
#else
/*
 * SAMD21 and friends: the scheduler is NOT running yet when setup() is called,
 * and start() must not be run before it is.
 *
 * This used to be `do { fn(); vTaskStartScheduler(); } while(0)` -- start()
 * called on the bare metal, scheduler afterwards. That looks harmless and is
 * not, because of how this port handles critical sections (tasks.c,
 * portCRITICAL_NESTING_IN_TCB):
 *
 *     void vTaskEnterCritical( void ) {
 *         portDISABLE_INTERRUPTS();                  // always
 *         if( xSchedulerRunning != pdFALSE ) { ...nesting++... }
 *     }
 *     void vTaskExitCritical( void ) {
 *         if( xSchedulerRunning != pdFALSE ) { ...nesting--; if 0 -> enable... }
 *     }                                              // else: does NOTHING
 *
 * Enter always masks interrupts; exit only unmasks them once the scheduler is
 * running. So the FIRST critical section taken before vTaskStartScheduler()
 * masks interrupts for good -- and xTaskCreate() takes one internally
 * (prvAddNewTaskToReadyList). Every Eris start() opens with Heartbeat::start(),
 * so interrupts died on line one and stayed dead for the rest of start():
 * SysTick stopped, millis()/micros()/delay() stopped advancing, and UART, I2C
 * and USB interrupts stopped firing. Any driver bring-up that waits on a
 * timeout or an interrupt-driven transfer hangs right there -- the board
 * prints setup()'s last line and freezes, with nothing to show for it.
 *
 * The fix is to give start() a task of its own and let the scheduler run it,
 * which is what the other three platforms were already doing: ChibiOS runs it
 * as the main thread via chBegin(), and nRF52/ESP32 call it from a task that
 * is already scheduled. Now all four agree -- start() ALWAYS runs with the
 * scheduler up and interrupts enabled.
 *
 * The bootstrap task runs above every Eris thread so start() still completes
 * before the threads it creates get to run, preserving the old ordering, and
 * deletes itself afterwards so its stack goes back to the heap.
 */
#ifndef ERIS_BOOTSTRAP_STACK
// Generous on purpose: start() is where device bring-up, sprintf and float
// printing happen, and it is freed again the moment start() returns.
#define ERIS_BOOTSTRAP_STACK (2 * ERIS_STACK_LARGE)
#endif
#ifndef ERIS_BOOTSTRAP_PRIORITY
#define ERIS_BOOTSTRAP_PRIORITY (ERIS_NORMAL_PRIORITY + 3)
#endif

// static inline, not static: eris_rtos.h is included by every translation unit
// and a plain static would draw -Wunused-function from all of them.
static inline void erisBootstrapTask(void * arg) {
    void (*startFn)(void) = (void (*)(void))(uintptr_t)arg;
    if (startFn != NULL) startFn();
    vTaskDelete(NULL);
}

#define eris_scheduler_start(fn)                                              \
    do {                                                                      \
        xTaskCreate(erisBootstrapTask, "erisboot",                            \
                    ERIS_BOOTSTRAP_STACK / sizeof(StackType_t),               \
                    (void *)(uintptr_t)(fn), ERIS_BOOTSTRAP_PRIORITY, NULL);  \
        vTaskStartScheduler();                                                \
    } while(0)
#endif

// --- Run: start the scheduler from setup() ---
// nRF52: eris_scheduler_start() just calls fn() and returns, so setup() returns
//        and the loop task yields to the equal-priority Eris threads. Do NOT
//        spin here (a while(1) would starve them — see lessons_learned.md §4).
// Other FreeRTOS: eris_scheduler_start() starts the scheduler and never returns.
// Either way, ERIS_RUN is the single portable idiom flavors should use.
#define ERIS_RUN(fn)  eris_scheduler_start(fn)

// --- Thread sleep ---
#define eris_sleep_ms(ms)       vTaskDelay(pdMS_TO_TICKS(ms))

/*
 * Sleep until the ABSOLUTE deadline in *next, matching ChibiOS chThdSleepUntil():
 * if the deadline has already passed, return immediately and leave *next alone.
 * Callers own *next and advance it themselves (`next += ERIS_MS_TO_TICKS(p)`),
 * which is what keeps a periodic thread free of cumulative drift.
 *
 * This deliberately does NOT use vTaskDelayUntil(). That function takes a
 * PERIOD, not a deadline, and advances *next itself -- so handing it
 * `*next - now` (the time REMAINING) on top of a *next the caller had already
 * advanced both double-counted the increment and, worse, passed 0 whenever the
 * tick had already reached the deadline. vTaskDelayUntil() opens with
 *
 *     configASSERT( ( xTimeIncrement > 0U ) );
 *
 * so a thread whose period is short enough to elapse before it gets here
 * asserts and the firmware dies (the SAMD21 config prints "ASSERT: <fn> :#<n>"
 * and calls assertBlink()). A 1 ms thread hit that on essentially every tick;
 * a 4 ms one mostly survived but ran at the wrong, drifting rate. If the
 * deadline was already PAST, `*next - now` underflowed to a huge unsigned
 * instead and the thread slept until the tick counter wrapped. None of those
 * is what the caller asked for.
 *
 * The signed difference handles tick-counter wrap for any lateness under 2^31
 * ticks. The read-then-delay window can cost one extra tick of jitter if this
 * thread is preempted in between; *next is absolute, so that never accumulates.
 */
static inline void eris_sleep_until(TickType_t *next) {
    int32_t remaining = (int32_t)(*next - xTaskGetTickCount());
    if (remaining > 0) {
        vTaskDelay((TickType_t)remaining);
    }
}

static inline TickType_t eris_get_time(void) {
    return xTaskGetTickCount();
}

// --- Mailbox operations (using FreeRTOS Queue) ---
#define eris_mb_init(mb, buf, size) \
    do { (void)(buf); *(mb) = xQueueCreate((size), sizeof(eris_msg_t)); } while(0)

#define eris_mb_post_i(mb, msg) \
    do { eris_msg_t _eris_m = (eris_msg_t)(msg); xQueueSend(*(mb), &_eris_m, 0); } while(0)

static inline eris_msg_t eris_mb_fetch_i_func(eris_mailbox_t *mb, eris_msg_t *msgp) {
    if (xQueueReceive(*mb, msgp, 0) == pdPASS) return (eris_msg_t)pdPASS;
    return (eris_msg_t)pdFAIL;
}
#define eris_mb_fetch_i(mb, msgp)         eris_mb_fetch_i_func(mb, msgp)

#define eris_mb_free_count_i(mb)          uxQueueSpacesAvailable(*(mb))
#define eris_mb_used_count_i(mb)          uxQueueMessagesWaiting(*(mb))
#define eris_mb_reset_i(mb)               xQueueReset(*(mb))
#define eris_mb_resume(mb)                do { /* no-op for FreeRTOS */ } while(0)

// --- Thread creation ---
#define ERIS_THREAD_WA(name, size)        /* empty - FreeRTOS allocates dynamically */
#define ERIS_THREAD_FUNC(name)            static void name(void *arg)

#ifdef ERIS_ESP32
// Two ESP32 differences from vanilla FreeRTOS:
//  1. usStackDepth is in BYTES here, so do NOT divide by sizeof(StackType_t) --
//     that would hand every thread a quarter of the stack it asked for.
//  2. It is SMP. Eris's buffers and critical sections were written against a
//     single-core model, so pin every Eris thread to one core; that keeps the
//     concurrency identical to the Teensy/nRF52 ports (preemption, no true
//     parallelism). Override ERIS_ESP32_CORE if you really want them elsewhere.
#ifndef ERIS_ESP32_CORE
  #if defined(CONFIG_FREERTOS_NUMBER_OF_CORES) && (CONFIG_FREERTOS_NUMBER_OF_CORES > 1)
    #define ERIS_ESP32_CORE 1   // APP_CPU: the core Arduino's loopTask runs on
  #else
    #define ERIS_ESP32_CORE 0   // single-core parts (S2, C3, C6, H2)
  #endif
#endif
#define eris_thread_create(wa_name, stack_bytes, prio, func, arg_val) \
    ({ TaskHandle_t _h = NULL; \
       xTaskCreatePinnedToCore(func, #func, (stack_bytes), (arg_val), (prio), &_h, ERIS_ESP32_CORE); \
       _h; })
#else
#define eris_thread_create(wa_name, stack_bytes, prio, func, arg_val) \
    ({ TaskHandle_t _h = NULL; \
       xTaskCreate(func, #func, ((stack_bytes) / sizeof(StackType_t)), (arg_val), (prio), &_h); \
       _h; })
#endif

// --- Thread suspend/resume (used by error.cpp) ---
static inline eris_msg_t eris_thread_suspend(eris_thread_ref_t *ref) {
    *ref = xTaskGetCurrentTaskHandle();
    uint32_t val = 0;
    xTaskNotifyWait(0, ULONG_MAX, &val, portMAX_DELAY);
    return (eris_msg_t)val;
}

static inline void eris_thread_resume_i(eris_thread_ref_t *ref, eris_msg_t msg) {
    if (*ref != NULL) {
        xTaskNotify(*ref, (uint32_t)msg, eSetValueWithOverwrite);
    }
}

// --- Binary semaphore ---
// ChibiOS chBSemObjectInit(sem, true) means "initially taken" (not signaled).
// FreeRTOS xSemaphoreCreateBinary() starts as taken (empty).
// If state==true (taken), just create. If state==false (signaled), create and give.
#define eris_bsem_init(sem, state) \
    do { *(sem) = xSemaphoreCreateBinary(); if (!(state)) xSemaphoreGive(*(sem)); } while(0)

#define eris_bsem_wait_timeout(sem, ticks) \
    ((xSemaphoreTake(*(sem), (ticks)) == pdPASS) ? (eris_msg_t)pdPASS : (eris_msg_t)pdFAIL)

#define eris_bsem_signal(sem)       xSemaphoreGive(*(sem))
#define eris_bsem_signal_i(sem)     xSemaphoreGiveFromISR(*(sem), NULL)
#define eris_bsem_reset(sem, state) \
    do { xQueueReset((QueueHandle_t)(*(sem))); if (!(state)) xSemaphoreGive(*(sem)); } while(0)

// --- Mutex ---
#define eris_mutex_init(mtx)        do { *(mtx) = xSemaphoreCreateMutex(); } while(0)
#define eris_mutex_lock(mtx)        xSemaphoreTake(*(mtx), portMAX_DELAY)
#define eris_mutex_unlock(mtx)      xSemaphoreGive(*(mtx))

#endif // ERIS_USE_FREERTOS

#endif // ERIS_RTOS_H

// FreeRTOS static-allocation callbacks for Eris flavors.
//
// When configSUPPORT_STATIC_ALLOCATION is enabled, FreeRTOS requires the
// application to supply the memory for the idle and timer tasks. Historically
// every flavor pasted these two functions into its .ino; they are identical, so
// they live here once and every flavor that links eriscommon gets them for free.
//
// nRF52 cores already provide these in their own rtos.cpp, so defining them here
// too would be a multiple definition. Skip them there (see lessons_learned.md §4).
// On ChibiOS flavors ERIS_USE_FREERTOS is undefined, so this whole file is empty.

#include <eris_rtos.h>

// ESP32: the single global spinlock backing ERIS_CRITICAL_ENTER/EXIT. The IDF
// port is SMP, so a critical section needs a real portMUX; defining it once here
// (rather than per translation unit) is what makes the section actually mutually
// exclusive across all of eriscommon and the flavor sketch.
#ifdef ERIS_ESP32
portMUX_TYPE erisCriticalMux = portMUX_INITIALIZER_UNLOCKED;
#endif

// ESP32 also supplies its own idle/timer task memory in the core, so the static
// allocation callbacks below must be skipped there for the same reason as nRF52.
#if defined(ERIS_USE_FREERTOS) && !defined(NRF52_SERIES) && !defined(ERIS_ESP32)

extern "C" {

static StaticTask_t xIdleTaskTCB;
static StackType_t  uxIdleTaskStack[configMINIMAL_STACK_SIZE];

void vApplicationGetIdleTaskMemory(StaticTask_t **ppxIdleTaskTCBBuffer,
                                   StackType_t **ppxIdleTaskStackBuffer,
                                   uint32_t *pulIdleTaskStackSize) {
  *ppxIdleTaskTCBBuffer   = &xIdleTaskTCB;
  *ppxIdleTaskStackBuffer = uxIdleTaskStack;
  *pulIdleTaskStackSize   = configMINIMAL_STACK_SIZE;
}

static StaticTask_t xTimerTaskTCB;
static StackType_t  uxTimerTaskStack[configTIMER_TASK_STACK_DEPTH];

void vApplicationGetTimerTaskMemory(StaticTask_t **ppxTimerTaskTCBBuffer,
                                    StackType_t **ppxTimerTaskStackBuffer,
                                    uint32_t *pulTimerTaskStackSize) {
  *ppxTimerTaskTCBBuffer   = &xTimerTaskTCB;
  *ppxTimerTaskStackBuffer = uxTimerTaskStack;
  *pulTimerTaskStackSize   = configTIMER_TASK_STACK_DEPTH;
}

}

#endif // ERIS_USE_FREERTOS && !NRF52_SERIES && !ERIS_ESP32

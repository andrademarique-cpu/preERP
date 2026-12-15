#include "heartbeat.h"
#include <eris_rtos.h>

namespace Heartbeat {

// Sleep-only thread: it exists to keep the scheduler with at least one user
// thread and as a convenient hook for a status-LED toggle. ERIS_STACK_TINY is
// enough because it does no real work (see lessons_learned.md §1 on stack tiers).
ERIS_THREAD_WA(waHeartbeat, ERIS_STACK_TINY);
ERIS_THREAD_FUNC(HeartbeatThread) {
  (void)arg;
  while (1) {
    // Hook for a heartbeat LED, e.g. digitalWrite(PIN_LED, !digitalRead(PIN_LED));
    eris_sleep_ms(250);
  }
}

void start() {
  eris_thread_create(waHeartbeat, ERIS_STACK_TINY, ERIS_NORMAL_PRIORITY,
                     HeartbeatThread, NULL);
}

} // namespace Heartbeat

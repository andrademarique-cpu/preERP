#ifndef ERIS_HEARTBEAT_H
#define ERIS_HEARTBEAT_H

// Heartbeat: a minimal sleep-only RTOS thread.
//
// Historically every flavor carried an identical "Thread1" that just slept in a
// loop, present so there was always at least one user thread and a place to hang
// an optional LED blink. It is promoted here so flavors call Heartbeat::start()
// instead of re-pasting the thread, working-area, and create boilerplate.
namespace Heartbeat {
  void start();
}

#endif // ERIS_HEARTBEAT_H

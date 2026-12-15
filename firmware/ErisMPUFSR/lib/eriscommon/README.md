# Eris Common

Shared Arduino library that provides the runtime building blocks used by every Eris firmware flavor.

If you're new to Eris, start at the top-level project [README](https://github.com/jonathancamargo/Eris) — this document is a reference for what lives inside this library.

## What's in here

| File | Purpose |
|------|---------|
| `eris_rtos.h` | RTOS abstraction layer. Auto-detects ChibiOS (`ChRt.h`) or FreeRTOS (`Arduino_FreeRTOS.h`, `Seeed_Arduino_FreeRTOS.h`, `STM32FreeRTOS.h`) and exposes a portable API: `eris_thread_create`, `eris_sleep_ms`, `eris_mutex_*`, `eris_bsem_*`, `eris_mb_*`, `ERIS_THREAD_WA/_FUNC`, `ERIS_CRITICAL_ENTER/EXIT`, etc. |
| `buffers.h` / `buffers.cpp` | `ErisBuffer<T>` — thread-safe circular buffer with missed-sample tracking. Backbone of the ISR/thread → streaming pipeline. |
| `packet.h` / `packet.cpp` | `Packet` class — COBS-encoded framing for serial transport. Three packet types: `D` (data), `T` (text), `E` (error). |
| `eriscommon.h` / `eriscommon.cpp` | `eriscommon::print/println` helpers. Toggle between raw `Serial` and packet-encapsulated text via `setPrintPacketMode(true)`. |
| `eris_streaming.h` | `StreamSamples<T>(buffer, packet)` template — fetches a buffer's samples and appends them to a packet for serial transmission. |
| `eris_sd.h` | SD-card recording task helpers (mailbox-driven). |
| `error.h` / `error.cpp` | `Error::start()` / `Error::RaiseError()` — error-notification thread that flashes the LED and emits `E`-typed packets. |

## RTOS abstraction at a glance

```cpp
#include <eris_rtos.h>     // auto-detects ChibiOS or FreeRTOS

ERIS_THREAD_WA(waMyTask, ERIS_STACK_MEDIUM);
ERIS_THREAD_FUNC(MyTask) {
    while (1) {
        // ...
        eris_sleep_ms(10);
    }
}

void start() {
    eris_thread_create(waMyTask, ERIS_STACK_MEDIUM,
                       ERIS_NORMAL_PRIORITY, MyTask, NULL);
}

void setup() {
    Serial.begin(115200);
    eris_scheduler_start(start);   // chBegin(start) on ChibiOS;
                                   // start(); vTaskStartScheduler() on FreeRTOS
}
```

Manual override (place before any `<eris_rtos.h>` include):
```cpp
#define ERIS_USE_CHIBIOS    // force ChibiOS
#define ERIS_USE_FREERTOS   // force FreeRTOS
```

Stack-size tiers (`ERIS_STACK_TINY` / `_SMALL` / `_MEDIUM` / `_LARGE`) are tuned per-RTOS — ChibiOS tiers are smaller because of HW FPU support and lower context-switch overhead on Cortex-M4F (Teensy), while FreeRTOS tiers add headroom for SAMD21/Cortex-M0+ targets.

## Installation

This library lives outside the main Eris repo (so it can be installed once and used by all flavors). Copy or symlink it into your Arduino libraries folder:

**Linux / macOS**
```bash
cp -r eriscommon ~/Arduino/libraries/
# or symlink during development:
ln -s "$PWD/eriscommon" ~/Arduino/libraries/eriscommon
```

**Windows (PowerShell)**
```powershell
Copy-Item -Recurse eriscommon "$HOME\Documents\Arduino\libraries\"
```

You also need one RTOS library installed via Arduino Library Manager:
- `ChRt` (ChibiOS port — recommended for Teensy)
- `Arduino_FreeRTOS`, `Seeed_Arduino_FreeRTOS`, or `STM32FreeRTOS` (depending on board)

## Compatibility

Tested on:
- Teensy 3.x / 4.x (ChibiOS via ChRt)
- Seeeduino XIAO SAMD21 (FreeRTOS)
- Arduino Due (FreeRTOS)

`architectures=*` in `library.properties` — header is portable, but the underlying RTOS library you install must support your board.

## License

MIT (see top-level `LICENSE` in the Eris repo).

Maintainer: Jonathan Camargo

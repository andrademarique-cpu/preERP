#ifndef ERIS_MODULE_BLE_TRANSPORT_H
#define ERIS_MODULE_BLE_TRANSPORT_H

// Optional Bluetooth LE transport (Nordic UART Service) for nRF52 boards.
//
// Exposes NUS as an Arduino Stream so SerialCom can repoint both the outbound
// Packet (data) and the inbound SerialCommand reader (commands) at the radio.
// COBS framing is unchanged; the host reassembles notifications on 0x00.
//
// Gated on __has_include(<bluefruit.h>): compiles to nothing on cores without
// the Bluefruit library, so every flavor may include this header
// unconditionally. On nRF52 the SKETCH must also literally
// `#include <bluefruit.h>` -- Arduino only adds a library's include path when a
// source names one of its headers, and __has_include cannot do that on its own
// (see Firmware/NRF52_PORT_NOTES.md).
//
// Flavors do not call this directly. Call SerialCom::useBLE(name) from setup()
// before ERIS_RUN; SerialCom::start() brings the radio up and does the swap.

#include <Arduino.h>

#if __has_include(<bluefruit.h>)
#define ERIS_HAS_BLE 1
#include <bluefruit.h>

// Streaming tick while on BLE. Longer than USB's 10 ms so each packet batches
// more samples: fewer, fuller notifications (lessons_learned.md §12).
#ifndef ERIS_BLE_STREAM_PERIOD_MS
#define ERIS_BLE_STREAM_PERIOD_MS 100
#endif

// A write that cannot make progress for this long is abandoned rather than
// wedging the streaming thread forever.
#ifndef ERIS_BLE_STALL_MS
#define ERIS_BLE_STALL_MS 2000
#endif

namespace BLETransport {

// BLEUart::write() returns short when the SoftDevice notification queue is
// full, and PacketSerial::send() never checks the return value -- so a busy
// link silently truncated packets and shredded COBS framing. This wrapper
// loops until every byte is accepted, yielding so the radio can drain.
class BackpressureUart : public Stream {
  public:
    explicit BackpressureUart(BLEUart & uart) : uart_(uart) {}

    size_t write(uint8_t b) override { return write(&b, 1); }
    size_t write(const uint8_t * buf, size_t len) override;

    int  available(void) override { return uart_.available(); }
    int  read(void) override      { return uart_.read(); }
    int  peek(void) override      { return uart_.peek(); }
    // Deliberately empty: BLEUart::flush() CLEARS THE RX FIFO, which would
    // throw away half-received commands.
    void flush(void) override     {}

    using Print::write;

  private:
    BLEUart & uart_;
};

// Bring up Bluefruit + NUS and start advertising as `name`.
void start(const char * name);

// The back-pressured stream to hand to Packet / SerialCommand.
Stream & stream(void);

// True while a central is connected and has enabled notifications.
bool connected(void);

} // namespace BLETransport

#endif // __has_include(<bluefruit.h>)

#endif // ERIS_MODULE_BLE_TRANSPORT_H

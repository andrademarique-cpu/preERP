#include "ble_transport.h"

#if __has_include(<bluefruit.h>)

namespace BLETransport {

static BLEUart bleuart;
static BackpressureUart bpuart(bleuart);

bool connected(void) {
    return Bluefruit.connected() && bleuart.notifyEnabled();
}

Stream & stream(void) { return bpuart; }

size_t BackpressureUart::write(const uint8_t * buf, size_t len) {
    // Nobody listening: report success so the streaming thread keeps draining
    // its buffers instead of blocking until a phone shows up.
    if (!connected()) return len;

    size_t sent = 0;
    uint32_t lastProgress = millis();
    while (sent < len) {
        size_t n = uart_.write(buf + sent, len - sent);
        if (n > 0) {
            sent += n;
            lastProgress = millis();
            continue;
        }
        if (!connected() || millis() - lastProgress > ERIS_BLE_STALL_MS) {
            break;   // disconnected or wedged: give up on this packet
        }
        delay(1);    // yield: the radio drains on the next connection event
    }
    return sent;
}

void start(const char * name) {
    // MTU 247 so a whole packet rides in one notification. Must precede begin().
    Bluefruit.configPrphBandwidth(BANDWIDTH_MAX);
    Bluefruit.begin();
    Bluefruit.setTxPower(4);
    Bluefruit.setName(name);
    // Ask for a 7.5-15 ms connection interval (units of 1.25 ms).
    Bluefruit.Periph.setConnInterval(6, 12);

    bleuart.begin();

    // Service UUID in the advertisement so hosts can filter on NUS; the name
    // goes in the scan response to keep the 31-byte advert within budget.
    Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
    Bluefruit.Advertising.addTxPower();
    Bluefruit.Advertising.addService(bleuart);
    Bluefruit.ScanResponse.addName();

    Bluefruit.Advertising.restartOnDisconnect(true);
    Bluefruit.Advertising.setInterval(32, 244);   // fast 20 ms, slow 152.5 ms
    Bluefruit.Advertising.setFastTimeout(30);     // seconds in fast mode
    Bluefruit.Advertising.start(0);               // advertise forever
}

} // namespace BLETransport

#endif // __has_include(<bluefruit.h>)

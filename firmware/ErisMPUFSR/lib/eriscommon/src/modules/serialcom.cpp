#include "serialcom.h"
#include "ble_transport.h"
#include <string.h>

#ifndef STREAMING_PERIOD_MS
#define STREAMING_PERIOD_MS 10
#endif

// Library code can't see per-flavor configuration.h, so fall back to the
// Arduino-standard built-in LED pin. Flavors that need a different pin can
// override LED_on/LED_off via their own command registration.
#ifndef PIN_LED
  #ifdef LED_BUILTIN
    #define PIN_LED LED_BUILTIN
  #else
    // Not every core defines LED_BUILTIN -- the generic ESP32 dev board variant
    // does not. GPIO2 is the on-board LED on the DevKitC and most ESP32 clones.
    #define PIN_LED 2
  #endif
#endif

extern const char firmwareInfo[];   // defined in each flavor's .ino

namespace SerialCom {

SerialCommand sCmd;

static eris_thread_ref_t readSerial = NULL;
static eris_thread_ref_t streamSerial = NULL;
static bool stream_en = false;
static const char * bleName = NULL;                    // set by useBLE()
static uint32_t streamPeriodMs = STREAMING_PERIOD_MS;  // BLE raises this

// --- Threads ---

ERIS_THREAD_WA(waReadSerial_T, ERIS_STACK_LARGE);
ERIS_THREAD_FUNC(ReadSerial_T) {
    while (1) {
        sCmd.readSerial();
        eris_sleep_ms(10);
    }
}

ERIS_THREAD_WA(waStreamSerial_T, ERIS_STACK_LARGE);
ERIS_THREAD_FUNC(StreamSerial_T) {
    while (1) {
        if (stream_en) Streaming::Stream();
        // ASCII is meant to be read, not logged: 250 lines/second is unreadable
        // in Serial Monitor and overruns the Plotter. See eris_ascii.h.
        eris_sleep_ms(ErisAscii::isAscii() ? ERIS_ASCII_PERIOD_MS
                                           : streamPeriodMs);
    }
}

// --- Universal handlers ---

void INFO() {
    packet.start(Packet::PacketType::TEXT);
    char temp[50];
    int num = sprintf(temp, "Firmware: %s", firmwareInfo);
    packet.append((uint8_t*)temp, num);
    packet.send();
}

void LED_on()  { Serial.println("LED on");  digitalWrite(PIN_LED, HIGH); }
void LED_off() { Serial.println("LED off"); digitalWrite(PIN_LED, LOW);  }

void StreamingStart() { stream_en = true; }
void StreamingStop()  { stream_en = false; Serial.println("Streaming off"); }

void SynchronizeTime() {
    ERIS_CRITICAL_ENTER();
    t0 = micros();
    ERIS_CRITICAL_EXIT();
}

void StreamingSetFeatures() {
    char* arg;
    ERIS_CRITICAL_ENTER();
    Streaming::ClearFunctions();
    arg = sCmd.next();
    while (arg != NULL) {
        bool found = Streaming::AddFunction(arg);
        if (!found) {
            Error::RaiseError(Error::COMMAND, (char*)"StreamingSetFeatures");
            Streaming::ClearFunctions();
            ERIS_CRITICAL_EXIT();
            return;
        }
        arg = sCmd.next();
    }
    ERIS_CRITICAL_EXIT();
    Serial.println("Features Ready");
}

// S_MODE ASCII [TIME] | S_MODE BIN
// Switches the streaming encoder. ASCII renders `label:value` text lines that
// the Arduino Serial Plotter graphs directly; BIN is the COBS binary protocol
// the Python driver speaks.
void SetMode() {
    char * arg = sCmd.next();
    if (arg == NULL) {
        Serial.print("Mode: ");
        Serial.println(ErisAscii::isAscii() ? "ASCII" : "BIN");
        return;
    }
    if (!strncasecmp(arg, "ASCII", 5)) {
        ErisAscii::setMode(ErisAscii::Text);
        // Optional second word: include timestamps. Off by default because a
        // rising timestamp trace wrecks the Serial Plotter's autoscale.
        char * opt = sCmd.next();
        ErisAscii::setIncludeTime(opt != NULL && !strncasecmp(opt, "TIME", 4));
        Serial.println("Mode: ASCII");
    } else if (!strncasecmp(arg, "BIN", 3)) {
        ErisAscii::setMode(ErisAscii::Binary);
        Serial.println("Mode: BIN");
    } else {
        Error::RaiseError(Error::COMMAND, (char*)"S_MODE expects ASCII or BIN");
    }
}

// DESC -- make the firmware describe its own wire format for the currently
// selected features (set with S_F). One TEXT packet per feature, then
// "DESC END". See eris_ascii.h for the format.
void Describe() {
    ErisAscii::beginDescribe();
    Streaming::Stream();       // walks the selected features; each reports itself
    ErisAscii::endDescribe();
}

void bootDefaults(const char * features, bool ascii) {
    ErisAscii::setMode(ascii ? ErisAscii::Text : ErisAscii::Binary);

    // AddFunction takes a mutable char*, and strtok writes into its input, so
    // work on a local copy rather than the caller's string literal.
    char buf[ERIS_STRBUFFER_SIZE];
    strncpy(buf, features, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';

    Streaming::ClearFunctions();
    for (char * tok = strtok(buf, " "); tok != NULL; tok = strtok(NULL, " ")) {
        if (!Streaming::AddFunction(tok)) {
            Error::RaiseError(Error::COMMAND, (char*)"bootDefaults: unknown feature");
            Streaming::ClearFunctions();
            return;
        }
    }
    stream_en = true;
}

void useBLE(const char * name) { bleName = name; }

void KillThreads()  { Serial.println("Killing threads"); }
void StartThreads() { Serial.println("Starting threads manually"); KillThreads(); }

static void printSineFields(const floatSample_t& s) { Serial.print(s.value, 2); }
void TransmitSineWave() { transmitBuffer(SineWave::buffer, "SineWave", printSineFields); }

void unrecognized(const char* command) {
    Error::RaiseError(Error::COMMAND);
    Serial.println("What?");
}

// --- Weak default flavor hook (no-op) ---

__attribute__((weak)) void registerCommands(SerialCommand& /*sCmd*/) {}

// --- Bootstrap ---

void start(void) {
    sCmd.addCommand("INFO",   INFO);
    sCmd.addCommand("ON",     LED_on);
    sCmd.addCommand("OFF",    LED_off);
    sCmd.addCommand("SINE",   TransmitSineWave);
    sCmd.addCommand("S_TIME", SynchronizeTime);
    sCmd.addCommand("TIME0",  SynchronizeTime);   // legacy alias used by ROS nodes
    sCmd.addCommand("S_F",    StreamingSetFeatures);
    sCmd.addCommand("S_ON",   StreamingStart);
    sCmd.addCommand("S_OFF",  StreamingStop);
    sCmd.addCommand("S_MODE", SetMode);
    sCmd.addCommand("DESC",   Describe);
    sCmd.addCommand("KILL",   KillThreads);
    sCmd.addCommand("START",  StartThreads);
    sCmd.setDefaultHandler(unrecognized);

    registerCommands(sCmd);   // flavor-specific extensions

    if (bleName != NULL) {
#if defined(ERIS_HAS_BLE)
        // Swap the whole link onto the radio before the threads start using it.
        BLETransport::start(bleName);
        packet.setStream(&BLETransport::stream());
        sCmd.setStream(BLETransport::stream());
        streamPeriodMs = ERIS_BLE_STREAM_PERIOD_MS;
        Serial.print("BLE transport advertising as ");
        Serial.println(bleName);
#else
        Serial.println("useBLE(): this core has no <bluefruit.h> -- staying on USB. "
                       "On nRF52, add #include <bluefruit.h> to the sketch.");
#endif
    }

    Serial.println("Serial Commands are ready");

    readSerial   = eris_thread_create(waReadSerial_T,   ERIS_STACK_LARGE, ERIS_NORMAL_PRIORITY+2,  ReadSerial_T,   NULL);
    streamSerial = eris_thread_create(waStreamSerial_T, ERIS_STACK_LARGE, ERIS_NORMAL_PRIORITY+3,  StreamSerial_T, NULL);
}

} // namespace SerialCom

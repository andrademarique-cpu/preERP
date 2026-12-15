#ifndef ERIS_MODULE_SERIALCOM_H
#define ERIS_MODULE_SERIALCOM_H

// Universal serial command handler. Owns the SerialCommand instance, the
// reader and streamer threads, and the canonical command set
// (INFO, ON, OFF, S_TIME/TIME0, S_F, S_ON, S_OFF, KILL, START, SINE).
//
// Per-flavor extension: implement SerialCom::registerCommands(sCmd) in your
// flavor's serialcommand.cpp to add flavor-specific commands.

#include <Arduino.h>
#include <SerialCommand.h>
#include <eriscommon.h>
#include <eris_rtos.h>
#include <modules/sinewave.h>
#include <eris_ascii.h>

namespace SerialCom {

extern SerialCommand sCmd;

// Spawns reader + streamer threads, registers common commands, then calls
// registerCommands() so the flavor can add its own.
void start(void);

// Boot defaults: select streaming features and turn streaming on without the
// user typing anything. Call from the flavor's start(), after SerialCom::start().
//
//     SerialCom::bootDefaults("IMU_0 IMU_1", true);   // true = ASCII
//
// This is what makes "plug the board in, open Serial Monitor, see data" work.
// `features` is a space-separated list of the same names S_F accepts. Pass
// ascii=false to boot straight into the binary protocol.
void bootDefaults(const char * features, bool ascii);

// Move the whole link (data out + commands in) onto Bluetooth LE (Nordic UART
// Service), advertising as `name`. Call from the sketch's setup() BEFORE
// ERIS_RUN; start() then brings the radio up and repoints packet + sCmd.
// Needs a core with the Bluefruit library (nRF52) AND a literal
// `#include <bluefruit.h>` in the sketch. Elsewhere it prints a warning and
// the link stays on USB.
void useBLE(const char * name);

// Flavor hook. Weak default is a no-op. Override per flavor.
void registerCommands(SerialCommand& sCmd);

// Universal handlers (exposed in case a flavor wants to remap or compose them).
void INFO();
void LED_on();
void LED_off();
void StreamingStart();
void StreamingStop();
void SynchronizeTime();
void StreamingSetFeatures();
void SetMode();
void Describe();
void KillThreads();
void StartThreads();
void TransmitSineWave();
void unrecognized(const char* command);

// Generic "dump buffer to serial" boilerplate used by per-flavor Transmit*.
// printFields gets called for each sample to render its per-type body.
template<typename T>
void transmitBuffer(ErisBuffer<T>& buf, const char* name, void (*printFields)(const T&)) {
    static T samples[MEMBUFFERSIZE];   // static avoids large stack frames in ReadSerial thread
    ERIS_CRITICAL_ENTER();
    int num = buf.FetchData(samples, (char*)name, MEMBUFFERSIZE);
    long missed = buf.missed();
    ERIS_CRITICAL_EXIT();
    Serial.print(name);
    Serial.print(":");
    Serial.print("(missed:");
    Serial.print(missed);
    Serial.print(") ");
    if (num > 0) {
        int i = 0;
        Serial.print("(@");
        Serial.print(samples[0].timestamp, 2);
        Serial.print("ms)");
        for (i = 0; i < num - 1; i++) {
            printFields(samples[i]);
            Serial.print(",");
        }
        printFields(samples[i]);
        Serial.print("(@");
        Serial.print(samples[i].timestamp, 2);
        Serial.println("ms)");
    } else {
        Serial.println();
    }
}

} // namespace SerialCom

// Streaming hooks each flavor's streaming.cpp must provide.
namespace Streaming {
    void Stream();
    void ClearFunctions();
    bool AddFunction(char* arg);
}

#endif

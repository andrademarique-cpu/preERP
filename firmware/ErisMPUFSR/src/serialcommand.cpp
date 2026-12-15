#include "Eris.h"
#include "serialcommands.h"
#include "imu.h"
#include "fsr.h"

namespace SerialCom {

// Human-readable R_FSR: "open", "12.3 kOhm" or "850 Ohm".
static String ohmText(float r) {
    if (isinf(r) || r > 5e6f) return String("open");
    if (r >= 1000.0f)         return String(r / 1000.0f, 1) + " kOhm";
    return String(r, 0) + " Ohm";
}

// FSR -- newest divider voltage and the R_FSR it implies.
void ShowFSR() {
    float mv = FSR::lastMv;
    if (isnan(mv)) { eriscommon::println("FSR: no sample yet"); return; }
    String s = String("FSR V = ") + String(mv, 1) + " mV | R_FSR = " + ohmText(FSR::ohmFromMv(mv))
             + " (R_fixed = " + String(FSR_R_FIXED, 0) + " Ohm)";
    eriscommon::println(s.c_str());
}

// FSRBASE -- rest level, noise and detection threshold, as the bench sketch
// did at boot. Do NOT touch the sensor while it runs (~2 s).
void FSRBaseline() {
    eriscommon::println("FSR baseline: do NOT touch the sensor for 2 s...");
    FSR::Baseline b;
    if (!FSR::measureBaseline(b)) {
        eriscommon::println("FSR baseline failed: the FSR sampling thread is not running");
        return;
    }
    String s = String("FSR base = ") + String(b.baseMv, 1) + " mV | noise = " + String(b.noiseMv, 2)
             + " mV | max = " + String(b.maxMv, 1) + " mV | threshold = " + String(b.thrMv, 1)
             + " mV (n = " + String(b.n) + ")";
    eriscommon::println(s.c_str());
    s = String("FSR detects when R_FSR drops below ") + ohmText(FSR::ohmFromMv(b.thrMv));
    eriscommon::println(s.c_str());
    if (b.baseMv > 300.0f) {
        eriscommon::println("FSR base is high: is it pressed, preloaded by the dome, or are FSR and R_fixed swapped?");
    }
}

// Static allocation to avoid large stack frames in the ReadSerial thread.
static IMUSample_t imusamples[MEMBUFFERSIZE];

void InitIMU() {
    IMU::InitIMU();
}

void ShowFailures() {
    eriscommon::println(IMU::failures);
}

void TransmitIMU() {
    // IMU [<idx>] — picks buffer 0 or 1; default is buffer 0.
    char *arg = sCmd.next();
    int imuidx = 0;
    if (arg != NULL) {
        Serial.print("IMU[");
        Serial.print(arg);
        Serial.print("] ");
        imuidx = atoi(arg);
        if (imuidx < 0 || imuidx >= IMU_COUNT) imuidx = 0;
    }
    ErisBuffer<IMUSample_t>* imubuffer = &IMU::buffer[imuidx];

    ERIS_CRITICAL_ENTER();
    int num = imubuffer->FetchData(imusamples, (char*)"IMU", MEMBUFFERSIZE);
    long missed = imubuffer->missed();
    ERIS_CRITICAL_EXIT();

    Serial.print("(missed:");
    Serial.print(missed);
    Serial.print(") ");
    if (num > 0) {
        uint8_t i = 0;
        Serial.print("(@");
        Serial.print(imusamples[0].timestamp, 2);
        Serial.print("ms)");
        for (i = 0; i < num - 1; i++) {
            Serial.print(imusamples[i].ax, 2);
            Serial.print(":");
            Serial.print(imusamples[i].ay, 2);
            Serial.print(":");
            Serial.print(imusamples[i].az, 2);
            Serial.print(",");
        }
        Serial.print("(@");
        Serial.print(imusamples[i].timestamp, 2);
        Serial.println("ms)");
    } else {
        Serial.println();
    }
}

void registerCommands(SerialCommand& sCmd) {
    sCmd.addCommand("INITIMU", InitIMU);
    sCmd.addCommand("IMU",     TransmitIMU);
    sCmd.addCommand("FAIL",    ShowFailures);
    sCmd.addCommand("FSR",     ShowFSR);
    sCmd.addCommand("FSRBASE", FSRBaseline);
}

} // namespace SerialCom

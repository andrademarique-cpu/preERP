#include "Eris.h"
#include "fsr.h"
#include "configuration.h"

#include <math.h>

namespace FSR{

volatile float lastMv = NAN;

// Baseline request, serviced by the sampling thread so that the ADC keeps a
// single owner. measureBaseline() resets the accumulators and sets reqLeft;
// the thread accumulates while reqLeft > 0 and counts it down.
static volatile uint16_t reqLeft = 0;
static double  accSum  = 0.0;
static double  accSum2 = 0.0;
static float   accMax  = 0.0f;
static uint16_t accN   = 0;

static const uint16_t BASELINE_SAMPLES =
    (uint16_t)((uint32_t)FSR_BASELINE_MS * FSR_FREQUENCY_HZ / 1000u);

// Averaged divider voltage, mV. Sampling thread only.
static float readMv(void){
  uint32_t sum = 0;
  for (uint8_t i = 0; i < FSR_OVERSAMPLE; i++) sum += (uint32_t)analogRead(PIN_FSR);
  return ((float)sum / FSR_OVERSAMPLE) * FSR_VREF_MV / (float)FSR_COUNTS_FS;
}

}

// ---------------------------------------------------------------------------
// The sensor: one analog channel, polled at FSR_FREQUENCY_HZ.
// Generates FSR::buffer, FSR::start() and the polling thread.
// ---------------------------------------------------------------------------
ERIS_SENSOR(FSR, FSRSample_t, FSR_FREQUENCY_HZ) {
  float mv = readMv();
  s.v_mv = mv;
  lastMv = mv;

  if (reqLeft > 0){
    accSum  += mv;
    accSum2 += (double)mv * mv;
    if (mv > accMax) accMax = mv;
    accN++;
    reqLeft = reqLeft - 1;
  }
  return true;
}

namespace FSR{

float ohmFromMv(float mv){
  if (mv < 1.0f) return INFINITY;
  return FSR_R_FIXED * (FSR_VREF_MV - mv) / mv;
}

bool measureBaseline(Baseline & out){
  ERIS_CRITICAL_ENTER();
  accSum = 0.0; accSum2 = 0.0; accMax = 0.0f; accN = 0;
  reqLeft = BASELINE_SAMPLES;
  ERIS_CRITICAL_EXIT();

  // Twice the nominal time as a margin; if the thread is not running at all
  // the request never drains and we give up instead of hanging the console.
  uint32_t since = millis();
  while (reqLeft > 0 && millis() - since < 2u * FSR_BASELINE_MS + 500u){
    eris_sleep_ms(20);
  }
  if (reqLeft > 0 || accN == 0){
    reqLeft = 0;
    return false;
  }

  double mean = accSum / accN;
  double var  = accSum2 / accN - mean * mean;
  out.baseMv  = (float)mean;
  out.noiseMv = (float)sqrt(var > 0.0 ? var : 0.0);
  out.maxMv   = accMax;
  out.thrMv   = fmaxf(out.baseMv + 6.0f * out.noiseMv + 5.0f, out.maxMv + 20.0f);
  out.n       = accN;
  return true;
}

// Flavor entry point: configure the ADC, then hand over to the generated
// start(). analogReadResolution() is global on the Teensy -- any other
// analogRead() in this firmware gets 12 bits too.
void begin(void){
  analogReadResolution(FSR_ADC_BITS);
  pinMode(PIN_FSR, INPUT);
  start();
  Serial.println("FSR ready");
}

}

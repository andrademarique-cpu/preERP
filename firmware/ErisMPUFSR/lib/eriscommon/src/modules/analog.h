#ifndef ERIS_MODULE_ANALOG_H
#define ERIS_MODULE_ANALOG_H

// Templated analog sampler driven by Teensy IntervalTimer ISR.
// Each flavor instantiates Analog::Driver<N> with its channel count.

#include <Arduino.h>
#include <IntervalTimer.h>
#include <eriscommon.h>
#include <eris_rtos.h>
#include <eris_customtypes.h>

namespace Analog {

template<uint8_t N>
class Driver {
public:
    ErisBuffer<AnalogSample<N>> buffer;

    void start(const uint32_t (&pins)[N], uint32_t period_us);

private:
    uint32_t pins_[N];
    IntervalTimer timer_;
    static Driver* instance_;
    static void isrSample();
};

template<uint8_t N>
Driver<N>* Driver<N>::instance_ = nullptr;

template<uint8_t N>
void Driver<N>::isrSample() {
    ERIS_CRITICAL_ENTER();
    AnalogSample<N> s;
    s.timestamp = ((float)(micros() - t0)) / 1.0e3f;
    for (uint8_t i = 0; i < N; i++) {
        int a = analogRead(instance_->pins_[i]);
        s.ch[i] = (float)a * 3.3f / 1024.0f;
    }
    instance_->buffer.append(s);
    ERIS_CRITICAL_EXIT();
}

template<uint8_t N>
void Driver<N>::start(const uint32_t (&pins)[N], uint32_t period_us) {
    instance_ = this;
    for (uint8_t i = 0; i < N; i++) pins_[i] = pins[i];
    buffer.init();
    timer_.begin(&Driver<N>::isrSample, period_us);
}

} // namespace Analog

#endif

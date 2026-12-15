#ifndef ERISCOMMON_CUSTOMTYPES_H
#define ERISCOMMON_CUSTOMTYPES_H

#include <stdint.h>
#include "eris_descriptor.h"

typedef struct floatSample{
  float timestamp;
  float value;
} floatSample_t;

ERIS_DESCRIBE_BEGIN(floatSample_t)
  ERIS_TIME (floatSample_t, timestamp)
  ERIS_FLOAT(floatSample_t, value)
ERIS_DESCRIBE_END(floatSample_t)

// Packed to 5 bytes (no alignment padding) so wire/SD format matches
// the Python Struct("timestamp" / Float32l, "value" / Int8ub) on the host side.
// Used by Sync:: digital-input change events.
typedef struct __attribute__((__packed__)) uint8_tSample{
  float timestamp;
  uint8_t value;
} uint8_tSample_t;

ERIS_DESCRIBE_BEGIN(uint8_tSample_t)
  ERIS_TIME(uint8_tSample_t, timestamp)
  ERIS_U8  (uint8_tSample_t, value)
ERIS_DESCRIBE_END(uint8_tSample_t)

// Generic N-channel analog sample. Per-flavor types alias this:
//   typedef AnalogSample<2> FSRSample_t;
template<uint8_t N>
struct AnalogSample {
  float timestamp;
  float ch[N];
};

// AnalogSample<N> is a template, so its descriptor is generated rather than
// written out. ERIS_DESCRIBE_CHANNELS cannot be used directly (it specializes on
// one concrete type name); this is the same machinery as a partial specialization.
template<uint8_t N>
struct ErisSchemaOf<AnalogSample<N>> {
    static const ErisSchema & get() {
        static constexpr ErisFieldPack<N> pack =
            erisMakeChannelFields<N>((uint16_t)offsetof(AnalogSample<N>, timestamp),
                                     (uint16_t)offsetof(AnalogSample<N>, ch));
        static constexpr ErisSchema s = { pack.f, (uint8_t)(N + 1),
                                          (uint16_t)sizeof(AnalogSample<N>) };
        return s;
    }
};

#endif

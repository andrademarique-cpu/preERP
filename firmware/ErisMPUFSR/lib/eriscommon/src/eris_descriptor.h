#ifndef ERIS_DESCRIPTOR_H
#define ERIS_DESCRIPTOR_H

#include <stdint.h>
#include <stddef.h>

/*
 * Sample-type descriptors.
 *
 * Eris streams a sample struct by memcpy'ing it (see eris_streaming.h), so the
 * streaming layer never learns what the fields are. That is why the host driver
 * has to hard-code each flavor's struct layout, and why the firmware cannot
 * print a sample as text without someone hand-writing a formatter per flavor.
 *
 * A descriptor attaches names and types to a sample struct so that layer can be
 * written once instead of per flavor.
 *
 * Declare it directly under the struct, in the same header:
 *
 *     typedef struct {
 *       float timestamp;
 *       float fx, fy, fz;
 *     } ForceSample_t;
 *
 *     ERIS_DESCRIBE_BEGIN(ForceSample_t)
 *       ERIS_TIME (ForceSample_t, timestamp)
 *       ERIS_FLOAT(ForceSample_t, fx)
 *       ERIS_FLOAT(ForceSample_t, fy)
 *       ERIS_FLOAT(ForceSample_t, fz)
 *     ERIS_DESCRIBE_END(ForceSample_t)
 *
 * ERIS_DESCRIBE_END static_asserts that the described fields account for every
 * byte of the struct. Add a field and forget to describe it and the build stops
 * -- which is the point. A silently missing column is the failure mode this is
 * built to prevent.
 *
 * That assert also catches struct padding. Padding is already a hazard for the
 * binary protocol (the host decodes a packed layout), so a build error naming
 * it is a feature, not an inconvenience. If it fires, either reorder fields
 * largest-first or declare the pad explicitly with ERIS_PAD.
 *
 * C++14 is the floor here (Seeeduino SAMD builds at -std=gnu++14), so this
 * stays with constexpr functions and static constexpr arrays -- no inline
 * variables, no if constexpr.
 */

// ---- Field types -----------------------------------------------------------
enum ErisFieldType : uint8_t {
    ERIS_T_F32 = 0,
    ERIS_T_U8,
    ERIS_T_I8,
    ERIS_T_U16,
    ERIS_T_I16,
    ERIS_T_U32,
    ERIS_T_I32,
    ERIS_T_PAD      // explicit padding: described, but carries no value
};

// Whether a field is a signal to plot/log, or metadata about the sample.
// The distinction matters: a monotonically rising timestamp fed to the Arduino
// Serial Plotter wrecks its autoscale and flattens every real trace.
enum ErisFieldRole : uint8_t {
    ERIS_ROLE_SIGNAL = 0,
    ERIS_ROLE_TIME   = 1,
    ERIS_ROLE_META   = 2
};

struct ErisField {
    const char *  name;
    uint16_t      offset;
    ErisFieldType type;
    ErisFieldRole role;
};

struct ErisSchema {
    const ErisField * fields;
    uint8_t           count;
    uint16_t          size;    // sizeof(the described struct)
};

// ---- Schema lookup by type -------------------------------------------------
// Lets generic code (eris_streaming.h) find a type's schema without the call
// site having to pass it. The primary template answers "undescribed" for every
// type, so a flavor that has not described its sample types still compiles and
// keeps working on the binary path -- only ASCII output needs a descriptor.
template<typename T>
struct ErisSchemaOf {
    static const ErisSchema & get() {
        static const ErisSchema none = { nullptr, 0, (uint16_t)sizeof(T) };
        return none;
    }
};

// ---- Compile-time size accounting ------------------------------------------
constexpr uint16_t erisFieldTypeSize(ErisFieldType t) {
    return (t == ERIS_T_F32 || t == ERIS_T_U32 || t == ERIS_T_I32) ? 4 :
           (t == ERIS_T_U16 || t == ERIS_T_I16)                    ? 2 :
                                                                     1;
}

// Recursive rather than looped: a constexpr function in C++14 may use a loop,
// but recursion also works in C++11 and costs nothing at compile time here.
constexpr uint16_t erisSumFields(const ErisField * f, uint16_t n) {
    return n == 0 ? 0
                  : (uint16_t)(erisFieldTypeSize(f[n - 1].type) + erisSumFields(f, (uint16_t)(n - 1)));
}

// Short wire tags used by the DESC command. Kept terse because a whole schema
// has to fit in one text packet.
inline const char * erisFieldTypeTag(ErisFieldType t) {
    switch (t) {
        case ERIS_T_F32: return "f32";
        case ERIS_T_U8:  return "u8";
        case ERIS_T_I8:  return "i8";
        case ERIS_T_U16: return "u16";
        case ERIS_T_I16: return "i16";
        case ERIS_T_U32: return "u32";
        case ERIS_T_I32: return "i32";
        case ERIS_T_PAD: return "pad";
        default:         return "?";
    }
}

// ---- Declaration macros ----------------------------------------------------
#define ERIS_DESCRIBE_BEGIN(T)                                                 \
    static constexpr ErisField eris_fields_##T[] = {

#define ERIS_FIELD_AS(T, member, tag, role_)                                   \
        { #member, (uint16_t)offsetof(T, member), tag, role_ },

#define ERIS_FLOAT(T, member) ERIS_FIELD_AS(T, member, ERIS_T_F32, ERIS_ROLE_SIGNAL)
#define ERIS_U8(T, member)    ERIS_FIELD_AS(T, member, ERIS_T_U8,  ERIS_ROLE_SIGNAL)
#define ERIS_I8(T, member)    ERIS_FIELD_AS(T, member, ERIS_T_I8,  ERIS_ROLE_SIGNAL)
#define ERIS_U16(T, member)   ERIS_FIELD_AS(T, member, ERIS_T_U16, ERIS_ROLE_SIGNAL)
#define ERIS_I16(T, member)   ERIS_FIELD_AS(T, member, ERIS_T_I16, ERIS_ROLE_SIGNAL)
#define ERIS_U32(T, member)   ERIS_FIELD_AS(T, member, ERIS_T_U32, ERIS_ROLE_SIGNAL)
#define ERIS_I32(T, member)   ERIS_FIELD_AS(T, member, ERIS_T_I32, ERIS_ROLE_SIGNAL)

// The sample's own time base. Printed as text, excluded from plot output.
#define ERIS_TIME(T, member)  ERIS_FIELD_AS(T, member, ERIS_T_F32, ERIS_ROLE_TIME)

// Non-signal bookkeeping carried in the sample (status flags, channel ids...).
#define ERIS_META_U8(T, member)  ERIS_FIELD_AS(T, member, ERIS_T_U8,  ERIS_ROLE_META)
#define ERIS_META_U16(T, member) ERIS_FIELD_AS(T, member, ERIS_T_U16, ERIS_ROLE_META)

// Explicit padding, for structs the compiler pads. Keeps the byte accounting
// honest instead of switching the check off.
#define ERIS_PAD(T, member)   ERIS_FIELD_AS(T, member, ERIS_T_PAD, ERIS_ROLE_META)

#define ERIS_DESCRIBE_END(T)                                                   \
    };                                                                         \
    static constexpr ErisSchema eris_schema_##T = {                            \
        eris_fields_##T,                                                       \
        (uint8_t)(sizeof(eris_fields_##T) / sizeof(ErisField)),                \
        (uint16_t)sizeof(T)                                                    \
    };                                                                         \
    template<> struct ErisSchemaOf<T> {                                   \
        static const ErisSchema & get() { return eris_schema_##T; }       \
    };                                                                    \
    static_assert(                                                             \
        erisSumFields(eris_fields_##T,                                         \
                      (uint16_t)(sizeof(eris_fields_##T) / sizeof(ErisField))) \
            == sizeof(T),                                                      \
        "ERIS_DESCRIBE for " #T " does not account for every byte of the "     \
        "struct. Either a field is missing from the descriptor, or the "       \
        "compiler inserted padding -- reorder fields largest-first, or "       \
        "declare the gap with ERIS_PAD.");

// ---- Generated descriptors for channel-array samples ------------------------
/*
 * ERIS_DESCRIBE_BEGIN/END needs one literal entry per field, which does not work
 * when the field *count* is a configuration constant:
 *
 *     typedef struct { float timestamp; float ch[EMG_NUMCHANNELS]; } EMGSample_t;
 *
 * That shape is most of Eris. ERIS_DESCRIBE_CHANNELS generates the table instead
 * -- one entry per channel, named ch0..chN-1 -- from the same constant the struct
 * uses, so raising the channel count updates the descriptor automatically.
 *
 * The table is built by a constexpr function and lives in flash. Filling a static
 * array on first use would have been shorter and would have put N+1 ErisField
 * structs in RAM on a part that has 32 KB of it.
 *
 * C++14 is the floor, and is what makes this work: relaxed constexpr allows the
 * loop below, and variable/alias templates are C++14 as well.
 */
#define ERIS_MAX_ANALOG_CHANNELS 32

constexpr const char * const erisChannelNameTable[ERIS_MAX_ANALOG_CHANNELS] = {
    "ch0", "ch1", "ch2", "ch3", "ch4", "ch5", "ch6", "ch7", "ch8", "ch9", "ch10", "ch11", "ch12", "ch13", "ch14", "ch15", "ch16", "ch17", "ch18", "ch19", "ch20", "ch21", "ch22", "ch23", "ch24", "ch25", "ch26", "ch27", "ch28", "ch29", "ch30", "ch31"
};

constexpr const char * erisChannelName(uint8_t i) {
    return (i < ERIS_MAX_ANALOG_CHANNELS) ? erisChannelNameTable[i] : "ch?";
}

template<uint8_t N>
struct ErisFieldPack { ErisField f[N + 1]; };

// tsOffset/chOffset come from offsetof at the call site, so this stays correct
// even if a flavor puts the timestamp somewhere other than first.
template<uint8_t N>
constexpr ErisFieldPack<N> erisMakeChannelFields(uint16_t tsOffset, uint16_t chOffset) {
    ErisFieldPack<N> r = {};
    r.f[0] = ErisField{ "timestamp", tsOffset, ERIS_T_F32, ERIS_ROLE_TIME };
    for (uint8_t i = 0; i < N; i++) {
        r.f[i + 1] = ErisField{ erisChannelName(i),
                                (uint16_t)(chOffset + sizeof(float) * i),
                                ERIS_T_F32, ERIS_ROLE_SIGNAL };
    }
    return r;
}

// Describe a `float timestamp; float MEMBER[N];` sample in one line.
// Use it at namespace scope, directly under the struct, like ERIS_DESCRIBE_END.
#define ERIS_DESCRIBE_CHANNELS(T, MEMBER, N)                                \
    static_assert(sizeof(T) == sizeof(float) * ((N) + 1),                   \
        "ERIS_DESCRIBE_CHANNELS(" #T "): this type is not exactly a float " \
        "timestamp followed by N floats. Describe it field-by-field with "  \
        "ERIS_DESCRIBE_BEGIN/END instead.");                                \
    template<> struct ErisSchemaOf<T> {                                     \
        static const ErisSchema & get() {                                   \
            static constexpr ErisFieldPack<(N)> pack =                      \
                erisMakeChannelFields<(N)>((uint16_t)offsetof(T, timestamp),\
                                           (uint16_t)offsetof(T, MEMBER));  \
            static constexpr ErisSchema s = { pack.f, (uint8_t)((N) + 1),   \
                                              (uint16_t)sizeof(T) };        \
            return s;                                                       \
        }                                                                   \
    };

// Access the schema for a described type.
#define ERIS_SCHEMA_OF(T) (eris_schema_##T)

#endif // ERIS_DESCRIPTOR_H

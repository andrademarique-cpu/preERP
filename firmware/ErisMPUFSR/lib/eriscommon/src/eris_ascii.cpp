#include "eris_ascii.h"
#include "eriscommon.h"   // the global `packet`
#include "error.h"
#include <string.h>

namespace ErisAscii {

static Mode s_mode        = Binary;
static bool s_includeTime = false;
static bool s_lineOpen    = false;   // has anything been written to this line?
static Stream * s_out     = NULL;    // stream the current line is going to

Mode getMode(void)        { return s_mode; }
void setMode(Mode m)      { s_mode = m; }
void setIncludeTime(bool on) { s_includeTime = on; }
bool includeTime(void)    { return s_includeTime; }

// ---- DESC ------------------------------------------------------------------
static bool s_describing = false;

bool describing(void) { return s_describing; }
void beginDescribe(void) { s_describing = true; }

static void sendTextPacket(const char * line) {
    packet.start(Packet::PacketType::TEXT);
    packet.append((const uint8_t *)line, strlen(line));
    packet.send();
}

void endDescribe(void) {
    s_describing = false;
    sendTextPacket("DESC END");
}

void printSchema(const ErisSchema & schema, const char * feature) {
    // Static, not stack: this runs on the command thread, whose stack tier is
    // sized for parsing rather than for a 256-byte frame. Single-threaded use.
    static char line[ERIS_DESC_LINE_MAX];

    const char * name = (feature != NULL) ? feature : "?";
    int n = snprintf(line, sizeof(line), "DESC %s ", name);
    if (n < 0 || (size_t)n >= sizeof(line)) return;
    size_t len = (size_t)n;

    if (schema.count == 0) {
        // Undescribed type: say so explicitly rather than emitting a feature
        // with no fields, which the host would silently decode as empty.
        snprintf(line + len, sizeof(line) - len, "UNDESCRIBED");
        sendTextPacket(line);
        return;
    }

    bool truncated = false;
    for (uint8_t i = 0; i < schema.count; i++) {
        const ErisField & f = schema.fields[i];
        const char * roleTag = (f.role == ERIS_ROLE_TIME) ? ":t"
                             : (f.role == ERIS_ROLE_META) ? ":m"
                             : (f.type == ERIS_T_PAD)     ? ":p"
                                                          : "";
        n = snprintf(line + len, sizeof(line) - len, "%s%s:%s%s",
                     (i == 0) ? "" : ",", f.name, erisFieldTypeTag(f.type), roleTag);
        if (n < 0 || (size_t)n >= sizeof(line) - len) { truncated = true; break; }
        len += (size_t)n;
    }

    if (truncated) {
        // Better a loud failure than a schema the host would decode wrongly.
        Error::RaiseError(Error::MEMORY, (char *)"DESC line overflow (raise ERIS_DESC_LINE_MAX)");
        return;
    }
    sendTextPacket(line);
}

void frameBegin(void) {
    s_lineOpen = false;
    s_out      = NULL;
}

void frameEnd(void) {
    if (s_lineOpen && s_out != NULL) s_out->println();
    s_lineOpen = false;
    s_out      = NULL;
}

// Read one field out of the raw sample bytes and print it.
static void printValue(Stream & out, const uint8_t * base, const ErisField & f) {
    const void * p = (const void *)(base + f.offset);
    switch (f.type) {
        case ERIS_T_F32: {
            float v;
            memcpy(&v, p, sizeof(v));          // memcpy, not a cast: the field
            out.print(v, ERIS_ASCII_DECIMALS); // need not be 4-byte aligned
            break;
        }
        case ERIS_T_U8:  { uint8_t  v; memcpy(&v,p,sizeof(v)); out.print((unsigned)v); break; }
        case ERIS_T_I8:  { int8_t   v; memcpy(&v,p,sizeof(v)); out.print((int)v);      break; }
        case ERIS_T_U16: { uint16_t v; memcpy(&v,p,sizeof(v)); out.print((unsigned)v); break; }
        case ERIS_T_I16: { int16_t  v; memcpy(&v,p,sizeof(v)); out.print((int)v);      break; }
        case ERIS_T_U32: { uint32_t v; memcpy(&v,p,sizeof(v)); out.print(v);           break; }
        case ERIS_T_I32: { int32_t  v; memcpy(&v,p,sizeof(v)); out.print(v);           break; }
        case ERIS_T_PAD:
        default:
            break;
    }
}

void printSample(Stream & out, const void * sample, const ErisSchema & schema,
                 const char * feature) {
    if (schema.count == 0 || sample == NULL) return;   // undescribed type

    const uint8_t * base = (const uint8_t *)sample;
    s_out = &out;

    for (uint8_t i = 0; i < schema.count; i++) {
        const ErisField & f = schema.fields[i];

        if (f.type == ERIS_T_PAD)            continue;
        if (f.role == ERIS_ROLE_META)        continue;
        if (f.role == ERIS_ROLE_TIME && !s_includeTime) continue;

        if (s_lineOpen) out.print(',');
        s_lineOpen = true;

        if (feature != NULL) { out.print(feature); out.print('.'); }
        out.print(f.name);
        out.print(':');
        printValue(out, base, f);
    }
}

} // namespace ErisAscii

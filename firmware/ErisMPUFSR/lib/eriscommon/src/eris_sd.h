#ifndef ERIS_SD_H
#define ERIS_SD_H

// RecordSamples() is only meaningful when SD recording is enabled. Flavors
// include this header unconditionally (via Eris.h), so when SDCARD is off the
// whole body compiles to nothing — no <SD.h> dependency, no File type needed.
#if SDCARD

#include "eriscommon.h"
#include "eris_rtos.h"
#include <SD.h>


template<typename T>
uint8_t RecordSamples(ErisBuffer<T> &buffer,File &file){
        if(!file){
          Error::RaiseError(Error::MEMORY,(char *)file.name());
          return 0;
        }
        //Fetch data from buffer
        T samples[MEMBUFFERSIZE];
	ERIS_CRITICAL_ENTER();
        uint8_t num=buffer.FetchData(samples,(char*)file.name(),MEMBUFFERSIZE);
        ERIS_CRITICAL_EXIT();
	//long missed=buffer.missed();
        //Save into SDCARD
        for (uint8_t i=0;i<num;i++){
          file.write((uint8_t*)&samples[i], sizeof(T));
          file.println();
        }
        //Close File
        return num;
}

#endif // SDCARD

#endif // ERIS_SD_H

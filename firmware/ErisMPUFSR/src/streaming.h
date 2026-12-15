
#ifndef STREAMING_H
#define STREAMING_H

#include <Arduino.h>
#include "Eris.h"
/*
All the functions related to streaming of data
*/


namespace Streaming{

bool AddFunction(char * arg);
void ClearFunctions();

//Functions should be declared as void and send the desired data via serial

// Sinusoidal wave
void SineWave();
void IMU_byIdx(int index);
void IMU_0();
void IMU_1();
void FSRVoltage();   // feature "FSR"
void Stream();

}


#endif

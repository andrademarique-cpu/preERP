#ifndef ERIS_STREAMING_H

#include "eriscommon.h"
#include "eris_ascii.h"
#include "eris_descriptor.h"


/*
 * `feature` is the label ASCII output prefixes onto every field name, so two
 * devices of the same sample type stay apart in the Serial Plotter legend
 * ("IMU_0.ax" vs "IMU_1.ax"). It is ignored on the binary path, and defaults to
 * nullptr so existing call sites are unchanged.
 */
template <typename T,uint8_t numsamples>
uint8_t StreamSamples(ErisBuffer<T> &buffer, Packet &packet, const char * feature = nullptr){
   /*
   * StreamSamples takes the information from a buffer and appends at most numsamples to the packet.
   *
   */
   // DESC: report this feature's layout instead of its data. Deliberately the
   // same call, same feature list, same order as the binary path -- that is what
   // keeps the reported schema and the actual bytes in step.
   if (ErisAscii::describing()){
      ErisAscii::printSchema(ErisSchemaOf<T>::get(), feature);
      return 0;
   }

   T samples[numsamples];
   uint8_t num=buffer.FetchData(samples,(char *)"stream",numsamples);
   //This returned all the samples that are in the buffer which can be
   // more or less than requested

   uint8_t toSend=(num<numsamples ? num : numsamples);   

   if (ErisAscii::isAscii()){
      // Monitor mode: render only the NEWEST sample, and drain the rest.
      // LOCAL PATCH (preERP, 2026-12-14). FetchData takes the OLDEST
      // `numsamples`, and `num` is how many were queued. Upstream printed the
      // newest of those and left the remainder queued. At 250 Hz into a 50 ms
      // tick, 12.5 samples arrive and 10 leave, so the 64-slot buffer stayed
      // full and every line was ~54 samples (~216 ms) old. Measured on the arm
      // as a 235 ms lag of the gyro behind get_angles. Fetch until empty.
      uint8_t left = num;
      while (left > numsamples){
         left = buffer.FetchData(samples,(char *)"stream",numsamples);
         toSend = (left<numsamples ? left : numsamples);
      }
      if (toSend>0)
         ErisAscii::printSample(*packet.out(), &samples[toSend-1],
                                ErisSchemaOf<T>::get(), feature);
      return toSend;
   }

   //long missed=buffer.missed();                 
   //Transmit buffer

   //Send the number of samples first as an uint8_t number
   
   packet.append((uint8_t *)&toSend,sizeof(uint8_t));

   //Add all the samples next to this
   for (uint8_t i=0;i<toSend;i++){
      packet.append((uint8_t *)&samples[i],sizeof(T));
   }     
   return toSend;
  }

template <typename T,uint8_t numsamples>
uint8_t StreamSamplesMemoryEfficient(ErisBuffer<T> &buffer, Packet &packet,T * samplesbuffer, const char * feature = nullptr){
   /*
   * StreamSamples takes the information from a buffer and appends at most numsamples to the packet.
   *
   */
   if (ErisAscii::describing()){
      ErisAscii::printSchema(ErisSchemaOf<T>::get(), feature);
      return 0;
   }

   //T samplesbuffer[numsamples];
   uint8_t num=buffer.FetchData(samplesbuffer,(char *)"stream",numsamples);
   //This returned all the samples that are in the buffer which can be
   // more or less than requested

   uint8_t toSend=(num<numsamples ? num : numsamples);   

   if (ErisAscii::isAscii()){
      // Drain to the newest, as in StreamSamples (LOCAL PATCH, see there).
      uint8_t left = num;
      while (left > numsamples){
         left = buffer.FetchData(samplesbuffer,(char *)"stream",numsamples);
         toSend = (left<numsamples ? left : numsamples);
      }
      if (toSend>0)
         ErisAscii::printSample(*packet.out(), &samplesbuffer[toSend-1],
                                ErisSchemaOf<T>::get(), feature);
      return toSend;
   }

   //long missed=buffer.missed();                 
   //Transmit buffer

   //Send the number of samples first as an uint8_t number
   
   packet.append((uint8_t *)&toSend,sizeof(uint8_t));

   //Add all the samples next to this
   for (uint8_t i=0;i<toSend;i++){
      packet.append((uint8_t *)&samplesbuffer[i],sizeof(T));
   }     
   return toSend;
  }



  
  #endif

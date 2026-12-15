#ifndef BUFFER_H
#define BUFFER_H

#include <Arduino.h>
#include "eriscommon.h"
#include "error.h"
#include "eris_rtos.h"

/* A class to handle buffers using RTOS mailbox/queue primitives */

template<typename DataType>
class ErisBuffer{

typedef struct {
  DataType data;
  bool inuse=0;
}buffer_t;


public:
  buffer_t bufferData[MEMBUFFERSIZE]; //Buffer for data content (unordered)
  eris_msg_t buffer_P[MEMBUFFERSIZE]; //Buffer for pointers to data content (ordered)
  eris_mailbox_t buffer; //mailbox/queue
  long droppedCounter=0; //Number of samples dropped
  /*
   * Set by init(), and checked by every operation below. The flag existed but
   * was never read, so a buffer that had not been init()ed went straight into
   * the RTOS primitive with a null handle. On FreeRTOS that is
   *
   *     ASSERT: uxQueueMessagesWaiting :#1985
   *
   * (configASSERT(xQueue) -- the queue was never created) and the firmware
   * stops there. The way to get into that state is easy and undramatic: select
   * a streaming feature whose sensor thread is not started, because init() is
   * called from the sensor's start(). Better to stream nothing than to die.
   */
  bool ready=false; //Buffer is initialized and operational
  bool append(DataType data); // Add new data to the buffer

  ErisBuffer(){}

  long missed(); // Return the number of missed samples so far and clear out the counter
  void init(); // Initialize buffer (Do this after the RTOS kernel is launched)

  uint8_t FetchData(DataType* dest,char * text,uint8_t numSamples); // Request nsamples of data in the buffer
  void clear(); // Clears the buffer removing all it's contents

};



template<typename DataType>
  bool ErisBuffer<DataType>::append(DataType data){
    if (!this->ready) return false;   // never init()ed -- see the `ready` comment
    ERIS_CRITICAL_ENTER();
     if (eris_mb_free_count_i(&this->buffer)>0){
      uint8_t index=0;
      for (uint8_t i=0;i<MEMBUFFERSIZE;i++){
        if (!bufferData[i].inuse){
             index=i;
             break;
        }
      }
      this->bufferData[index].data=data;
      this->bufferData[index].inuse=true;
      eris_msg_t msg=(eris_msg_t)&(this->bufferData[index]);
      eris_mb_post_i(&(this->buffer),msg);
      ERIS_CRITICAL_EXIT();
      return true;
    }
    else{
      //Remove the first message from the mailbox and increment missed counter
      eris_msg_t msg;
      eris_mb_fetch_i(&(this->buffer),&msg);
      this->droppedCounter=this->droppedCounter+1;
      (*(buffer_t*)msg).inuse=true;
      (*(buffer_t*)msg).data=data;
      eris_mb_post_i(&(this->buffer),msg);
      ERIS_CRITICAL_EXIT();
      return false;
    }

  }


template<typename DataType>
  long ErisBuffer<DataType>::missed(){
    if (!this->ready) return 0;
    long missed=this->droppedCounter;
    this->droppedCounter=0;
    return missed;
  }

  template<typename DataType>
  void ErisBuffer<DataType>::clear(){
    if (!this->ready) return;
    eris_mb_reset_i(&this->buffer);
	for (uint8_t i=0;i<MEMBUFFERSIZE;i++){
        bufferData[i].inuse=false;
    }
	this->droppedCounter=0;
	eris_mb_resume(&this->buffer);
  }


template<typename DataType>
  void ErisBuffer<DataType>::init(){
     eris_mb_init(&(this->buffer), this->buffer_P, MEMBUFFERSIZE);
     this->ready=true;
  }



template <typename DataType>
uint8_t ErisBuffer<DataType>::FetchData(DataType* dest,char text[],uint8_t numSamples){
   if (!this->ready) return 0;
   ERIS_CRITICAL_ENTER();
   uint8_t num=eris_mb_used_count_i(&(this->buffer));
   uint8_t tosend=numSamples;
   if (numSamples>num){
    tosend=num;
   }
   for (int i=0;i<tosend;i++){
      eris_msg_t msg;
      if(eris_mb_fetch_i(&(this->buffer),&msg)!=ERIS_MSG_OK){
        Error::RaiseError(Error::MEMORY,text);
      }
      dest[i]=(*(buffer_t *)msg).data;
      (*(buffer_t *)msg).inuse=false;
    }
  ERIS_CRITICAL_EXIT();
    return num;
}


#endif

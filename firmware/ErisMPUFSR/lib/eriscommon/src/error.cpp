#include "eris_rtos.h"
#include "eriscommon.h"
#include "error.h"



namespace Error {


eris_thread_ref_t processErrors = NULL;

bool enableErrorHandles;

void RaiseError(ErrorCode_t errorCode) {
    if (enableErrorHandles){
    //Resume the error handle task passing the error code
    eris_thread_resume_i(&processErrors,(eris_msg_t)errorCode);
    }
}

void RaiseError(ErrorCode_t errorCode,const char* text) {
    if (enableErrorHandles){
    //Resume the error handle task passing the error code
    eriscommon::setPacketType(Packet::PacketType::ERROR);
    eriscommon::print(text);
    eriscommon::setPacketType(Packet::PacketType::TEXT);
    eris_thread_resume_i(&processErrors,(eris_msg_t)errorCode);
    }
}

ERIS_THREAD_WA(waProcessErrors_T, ERIS_STACK_SMALL);
ERIS_THREAD_FUNC(ProcessErrors_T) {
  while(1){
    eris_msg_t msg = eris_thread_suspend(&processErrors);
    //Maybe save or log errors?
    eriscommon::setPacketType(Packet::PacketType::ERROR);
    switch ((ErrorCode_t)msg){
      case LOWBAT:
	eriscommon::print("<<ERROR>>Low battery<<ERROR>>");
        break;
      case BUFFER:
        eriscommon::print("<<ERROR>>Buffer<<ERROR>>");
        break;
      case CANBUS:
        eriscommon::print("<<ERROR>>CANBUS<<ERROR>>");
        break;
      case COMMAND:
        eriscommon::print("<<ERROR>>Unsupported command<<ERROR>>");
        break;
      case SENSOR:
        eriscommon::print("<<ERROR>>SENSOR<<ERROR>>");
        break;

      default:
        eriscommon::print("<<ERROR>>");
        break;
    }
    eriscommon::setPacketType(Packet::PacketType::TEXT);
  }
}

void ToggleErrorHandles(){
  if (enableErrorHandles==true){
    enableErrorHandles=false;
    eriscommon::printText(F("Errors disabled"));
  }
  else{
    enableErrorHandles=true;
    eriscommon::printText(F("Errors enabled"));
  }
}

void EnableErrorHandles(){
  enableErrorHandles=true;
  eriscommon::printText(F("Enable error handle"));
}
void DisableErrorHandles(){
  enableErrorHandles=false;
  eriscommon::printText(F("Disable error handle"));
}


void start(void) {
 enableErrorHandles=true;
 eris_thread_create(waProcessErrors_T, ERIS_STACK_SMALL, ERIS_NORMAL_PRIORITY, ProcessErrors_T, NULL);
}




}

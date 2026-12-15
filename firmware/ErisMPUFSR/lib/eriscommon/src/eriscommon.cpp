#include "eriscommon.h"
#include "packet.h"
#include <Arduino.h>

PrintHelper p; // global print helper instance
Packet packet(&Serial); // Use regular serial port for communication
long t0 = 0;  
char strbuffer[ERIS_STRBUFFER_SIZE] = "";  // shared scratch buffer (see eriscommon.h)

void eriscommon::setPrintPacketMode(bool enable){		
	p.packetMode(enable);
}

void eriscommon::setPacketType(Packet::PacketType ptype){
	p.setPacketType(ptype);
}

void eriscommon::print(const __FlashStringHelper *text){
	p.Print(text);
}

void eriscommon::print(const char * text){
	    p.Print(text);
}

void eriscommon::print(double f, int dec){
	    p.Print(f,dec);
}

void eriscommon::println(){
	    p.Println();
}

void eriscommon::println(const __FlashStringHelper *text){
	p.Println(text);
}

void eriscommon::println(const char * text){
	    p.Println(text);
}

void eriscommon::println(double f, int dec){
	    p.Println(f,dec);
}

// printText: emit a human-readable message as a TEXT packet.
//
// Both overloads were declared in eriscommon.h but never defined. error.cpp
// calls the F() one in four places, so the reference only ever resolved on
// cores where --gc-sections happened to discard those (uncalled) handlers --
// on ESP32 they survive and the link fails. Semantics follow the rest of
// error.cpp, which treats TEXT as the resting packet type.
void eriscommon::printText(const __FlashStringHelper *text){
	setPacketType(Packet::PacketType::TEXT);
	p.Println(text);
}

void eriscommon::printText(const char * text){
	setPacketType(Packet::PacketType::TEXT);
	p.Println(text);
}


void PrintHelper::packetMode(bool enable) {
	sendAsPacket = enable; 
}

void PrintHelper::setPacketType(Packet::PacketType ptype) {
	_ptype = ptype; 
}


bool PrintHelper::asPacket() {
	return sendAsPacket; 
}


size_t PrintHelper::write(uint8_t a){
	if(!sendAsPacket){ 
		Serial.write(a);
	}
	else{			
		packet.append(&a,sizeof(uint8_t));
	}	
	return 	0;
}	


void PrintHelper::Print(const __FlashStringHelper * ptr){
	    if(sendAsPacket){ 
			packet.start(_ptype);
		}
		this->print(ptr);	
		if(sendAsPacket){ 
			packet.send();
		}		
}


void PrintHelper::Print(const char* s){
	    if(sendAsPacket){ 
			packet.start(_ptype);
		}
		this->print(s);			
		if(sendAsPacket){ 
			packet.send();
		}	
}


void PrintHelper::Print(double f, int dec){
	    if(sendAsPacket){ 
			packet.start(_ptype);
		}
		this->print(f,dec);			
		if(sendAsPacket){ 
			packet.send();
		}	
}


void PrintHelper::Println(const char* s){
	    if(sendAsPacket){ 
			packet.start(_ptype);
		}
		this->println(s);			
		if(sendAsPacket){ 
			packet.send();
		}	
}


void PrintHelper::Println(){
	    if(sendAsPacket){ 
			packet.start(_ptype);
		}
		this->println("");			
		if(sendAsPacket){ 
			packet.send();
		}	
}


void PrintHelper::Println(double f, int dec){
	    if(sendAsPacket){ 
			packet.start(_ptype);
		}
		this->println(f,dec);			
		if(sendAsPacket){ 
			packet.send();
		}	
}

void PrintHelper::Println(const __FlashStringHelper *text){
	    if(sendAsPacket){ 
			packet.start(_ptype);
		}
		this->println(text);			
		if(sendAsPacket){ 
			packet.send();
		}	
}



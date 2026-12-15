#ifndef ERISCOMMON_H
#define ERISCOMMON_H

#include <Arduino.h>

#define MEMBUFFERSIZE 64 // Size for internal data buffers
#define ERRORBUFFERSIZE 10 // Size for internal data buffers

#include "eris_customtypes.h"
#include "error.h"
#include "buffers.h"
#include "packet.h" 
#include "Print.h"

extern Packet packet;  // Global packet object for handling communication in packets 
extern long t0;  // Global time reference for timestamping data, set at the start of the program

// Shared scratch buffer for sprintf-ing status text. Every flavor used to
// declare `extern char strbuffer[STRBUFFERSIZE]` in its own Eris.h, but three
// of them (ErisADS1299, ErisNextFlex, ErisTapok2) never defined it anywhere --
// their SD-record handlers only linked because --gc-sections discarded them.
// Owning it here fixes those and removes 18 duplicate declarations.
// Sized to the largest value any flavor asked for (128); override with a
// -D flag if a flavor genuinely needs more.
#ifndef ERIS_STRBUFFER_SIZE
#define ERIS_STRBUFFER_SIZE 128
#endif
extern char strbuffer[ERIS_STRBUFFER_SIZE];

// To avoid problems there should only be a single instance of packet?

// Create a global print helper instance


class eriscommon {	
	
	private:

    		
	public:
	static void setPrintPacketMode(bool enable); // Enable or disable packet mode for print function
			
	static void setPacketType(Packet::PacketType ptype);
	
	static void printText(const char* text); 		
	static void printText(const __FlashStringHelper *text);		
			
	static void print(const char[]);
        static void println(const char[]);
        static void println();
	
	static void print(const __FlashStringHelper *text);		
	static void println(const __FlashStringHelper *text);		

	static void print(double, int = 2);
	static void println(double, int = 2);



	
};




class PrintHelper : public Print {
	/// Print helper class to simplify printing data in both packet form and standard
	/// form in arduino.
	
	
	private:	
		bool sendAsPacket=false; //Global flag to determine if we should packet the prints			
		Packet::PacketType _ptype=Packet::PacketType::TEXT;
	public:
	
		PrintHelper (){};		
		void packetMode(bool enable);  //Set this helper in packet mode (1) or regular text mode (0)
		bool asPacket(); 	           //Check if it is on packet mode (1) or regular text mode(1)    
		void setPacketType(Packet::PacketType ptype); 			
		size_t write(uint8_t a);
		
		void Print(const __FlashStringHelper *);
        //static void print(const String &);
        void Print(const char[]);
        
        /*
		size_t print(char);
        size_t print(unsigned char, int = DEC);
        size_t print(int, int = DEC);
        size_t print(unsigned int, int = DEC);
        size_t print(long, int = DEC);
        size_t print(unsigned long, int = DEC);
        */
		void Print(double, int = 2);
		
        //size_t print(const Printable&);

        void Println(const __FlashStringHelper *);
        void Println(const char[]);
        void Println();
		/*
        size_t println(const String &s);
        size_t println(const char[]);
        size_t println(char);
        size_t println(unsigned char, int = DEC);
        size_t println(int, int = DEC);
        size_t println(unsigned int, int = DEC);
        size_t println(long, int = DEC);
        size_t println(unsigned long, int = DEC);
        */
		void Println(double, int = 2);
        /*
		size_t println(const Printable&);
        size_t println(void);
		*/
};


#endif

// 
// erisprint(3.1231,3)
//print()

//eriscommon::Print("ji");
// eriscommon::startprinting();
// erircommon::endprinting();

//Serial.print("Ji");
//eriscommon::print("Ji");
//




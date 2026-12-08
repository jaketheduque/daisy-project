#ifndef RF_TX_H
#define RF_TX_H

#include <Arduino.h>

// Initialize the RF transmitter pin
void rf_tx_init(int pin);

// Transmit a pulse train stored in PROGMEM.
// Pulses are signed longs: positive = HIGH duration (us), negative = LOW duration (us).
// Zeros are skipped (artifacts from capture).
void rf_tx_send(const long *pulses_pgm, unsigned int count);

#endif // RF_TX_H

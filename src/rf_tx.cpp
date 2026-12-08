#include "rf_tx.h"
#include <avr/pgmspace.h>

static int tx_pin = -1;

void rf_tx_init(int pin)
{
    tx_pin = pin;
    pinMode(tx_pin, OUTPUT);
    digitalWrite(tx_pin, LOW);
}

void rf_tx_send(const long *pulses_pgm, unsigned int count)
{
    if (tx_pin < 0) return;

    for (unsigned int i = 0; i < count; i++) {
        long pulse = pgm_read_dword(&pulses_pgm[i]);

        // Skip zero-duration pulses (capture artifacts)
        if (pulse == 0) continue;

        if (pulse > 0) {
            digitalWrite(tx_pin, HIGH);
            delayMicroseconds((unsigned int)pulse);
        } else {
            digitalWrite(tx_pin, LOW);
            delayMicroseconds((unsigned int)(-pulse));
        }
    }
    // Ensure TX pin is LOW when done
    digitalWrite(tx_pin, LOW);
}

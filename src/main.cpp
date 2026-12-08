/* Edge Impulse continuous audio inferencing
 * Seeed XIAO nRF52840 + MAX4466 analog microphone
 *
 * Uses the canonical EI double-buffer pattern: ISR fills inference.buffers[buf_select]
 * while the main loop runs the classifier on inference.buffers[buf_select ^ 1].
 * Sampling never stops, which is what continuous inferencing requires.
 */

#define EIDSP_QUANTIZE_FILTERBANK 1
#define EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW 2

#include <Adafruit_TinyUSB.h>
#include <daisy_project_inferencing.h>

// ---- Label Indexes & Thresholds ----
#define GO_LABEL 0
#define LEFT_LABEL 1
#define NOISE_LABEL 2
#define RIGHT_LABEL 3
#define STOP_LABEL 4
#define UNKNOWN_LABEL 5

#define RIGHT_THRESHOLD 0.5f
#define LEFT_THRESHOLD 0.9f
#define STOP_THRESHOLD 0.65f

// ---- Pin configuration ----
#define MIC_PIN A0
#define CHANGE_CHANNEL D5
#define BUZZ D6

#define BUTTON_PRESS_MS 60   // how long a button must be held LOW to register
#define SETTLE_MS       10   // gap between releasing one button and pressing the next

static int current_channel = 0;

// ---- EI double-buffer (canonical pattern) ----
typedef struct {
    signed short *buffers[2];
    unsigned char buf_select;
    unsigned char buf_ready;
    unsigned int  buf_count;
    unsigned int  n_samples;
} inference_t;

static inference_t inference;
static bool record_ready = false;
static bool debug_nn = false;

// Forward declarations
static bool microphone_inference_start(uint32_t n_samples);
static bool microphone_inference_record();
static int  microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr);
static void microphone_inference_end();

static void send_left();
static void send_right();
static void send_both();
static void send_update();
static bool send_busy();

// ---------------------------------------------------------------
// TIMER1 -> ADC sampling at 16 kHz
// ---------------------------------------------------------------

static void timer_setup(uint32_t sample_rate_hz)
{
    NRF_TIMER1->TASKS_STOP   = 1;
    NRF_TIMER1->MODE         = TIMER_MODE_MODE_Timer;
    NRF_TIMER1->BITMODE      = TIMER_BITMODE_BITMODE_32Bit;
    NRF_TIMER1->PRESCALER    = 0;
    NRF_TIMER1->CC[0]        = 16000000UL / sample_rate_hz;
    NRF_TIMER1->SHORTS       = TIMER_SHORTS_COMPARE0_CLEAR_Msk;
    NRF_TIMER1->INTENSET     = TIMER_INTENSET_COMPARE0_Msk;

    NVIC_SetPriority(TIMER1_IRQn, 3);
    NVIC_EnableIRQ(TIMER1_IRQn);
}

static void timer_start(void) { NRF_TIMER1->TASKS_CLEAR = 1; NRF_TIMER1->TASKS_START = 1; }
static void timer_stop(void)  { NRF_TIMER1->TASKS_STOP = 1; }

extern "C" void TIMER1_IRQHandler(void)
{
    if (NRF_TIMER1->EVENTS_COMPARE[0]) {
        NRF_TIMER1->EVENTS_COMPARE[0] = 0;

        if (!record_ready) return;

        int raw = analogRead(MIC_PIN);
        signed short sample = (signed short)((raw - 2048) * 16);

        inference.buffers[inference.buf_select][inference.buf_count++] = sample;

        if (inference.buf_count >= inference.n_samples) {
            inference.buf_select ^= 1;
            inference.buf_count   = 0;
            inference.buf_ready   = 1;
        }
    }
}

// ---------------------------------------------------------------
// Button-press state machines
// ---------------------------------------------------------------

enum SendState {
    SEND_IDLE,
    SEND_CHANGE_PRESS,
    SEND_CHANGE_RELEASE,
    SEND_BUZZ_PRESS,
    SEND_BUZZ_RELEASE,
    SEND_BOTH_BUZZ_PRESS,
    SEND_BOTH_BUZZ_RELEASE,
    SEND_BOTH_CHANGE_PRESS,
    SEND_BOTH_CHANGE_RELEASE,
    SEND_REVERT_PRESS,
    SEND_REVERT_RELEASE
};

static SendState send_state = SEND_IDLE;
static unsigned long send_next_ms = 0;

static bool send_busy() { return send_state != SEND_IDLE; }

static void send_left() {
    if (send_busy()) return;
    if (current_channel != 0) {
        digitalWrite(CHANGE_CHANNEL, LOW);
        send_state = SEND_CHANGE_PRESS;
        send_next_ms = millis() + BUTTON_PRESS_MS;
    } else {
        digitalWrite(BUZZ, LOW);
        send_state = SEND_BUZZ_PRESS;
        send_next_ms = millis() + BUTTON_PRESS_MS;
    }
}

static void send_right() {
    if (send_busy()) return;
    if (current_channel != 1) {
        digitalWrite(CHANGE_CHANNEL, LOW);
        send_state = SEND_CHANGE_PRESS;
        send_next_ms = millis() + BUTTON_PRESS_MS;
    } else {
        digitalWrite(BUZZ, LOW);
        send_state = SEND_BUZZ_PRESS;
        send_next_ms = millis() + BUTTON_PRESS_MS;
    }
}

static void send_both() {
    if (send_busy()) return;
    digitalWrite(BUZZ, LOW);
    send_state = SEND_BOTH_BUZZ_PRESS;
    send_next_ms = millis() + BUTTON_PRESS_MS;
}

static void send_update() {
    if (send_state == SEND_IDLE) return;
    if ((long)(millis() - send_next_ms) < 0) return;

    switch (send_state) {
        case SEND_CHANGE_PRESS:
            digitalWrite(CHANGE_CHANNEL, HIGH);
            current_channel ^= 1;
            send_state = SEND_CHANGE_RELEASE;
            send_next_ms = millis() + SETTLE_MS;
            break;
        case SEND_CHANGE_RELEASE:
            digitalWrite(BUZZ, LOW);
            send_state = SEND_BUZZ_PRESS;
            send_next_ms = millis() + BUTTON_PRESS_MS;
            break;
        case SEND_BUZZ_PRESS:
            digitalWrite(BUZZ, HIGH);
            send_state = SEND_BUZZ_RELEASE;
            send_next_ms = millis() + SETTLE_MS;
            break;
        case SEND_BUZZ_RELEASE:
            if (current_channel != 0) {
                digitalWrite(CHANGE_CHANNEL, LOW);
                send_state = SEND_REVERT_PRESS;
                send_next_ms = millis() + BUTTON_PRESS_MS;
            } else {
                send_state = SEND_IDLE;
            }
            break;

        case SEND_BOTH_BUZZ_PRESS:
            digitalWrite(BUZZ, HIGH);
            send_state = SEND_BOTH_BUZZ_RELEASE;
            send_next_ms = millis() + SETTLE_MS;
            break;
        case SEND_BOTH_BUZZ_RELEASE:
            digitalWrite(CHANGE_CHANNEL, LOW);
            send_state = SEND_BOTH_CHANGE_PRESS;
            send_next_ms = millis() + BUTTON_PRESS_MS;
            break;
        case SEND_BOTH_CHANGE_PRESS:
            digitalWrite(CHANGE_CHANNEL, HIGH);
            current_channel ^= 1;
            send_state = SEND_BOTH_CHANGE_RELEASE;
            send_next_ms = millis() + SETTLE_MS;
            break;
        case SEND_BOTH_CHANGE_RELEASE:
            digitalWrite(BUZZ, LOW);
            send_state = SEND_BUZZ_PRESS;   // rejoin normal path -> revert at end
            send_next_ms = millis() + BUTTON_PRESS_MS;
            break;

        case SEND_REVERT_PRESS:
            digitalWrite(CHANGE_CHANNEL, HIGH);
            current_channel ^= 1;
            send_state = SEND_REVERT_RELEASE;
            send_next_ms = millis() + SETTLE_MS;
            break;
        case SEND_REVERT_RELEASE:
            send_state = SEND_IDLE;
            break;

        default:
            send_state = SEND_IDLE;
            break;
    }
}

// ---------------------------------------------------------------
// Setup / loop
// ---------------------------------------------------------------

void setup()
{
    Serial.begin(115200);
    unsigned long t0 = millis();
    while (!Serial && millis() - t0 < 2000) { delay(10); }

    Serial.println("Edge Impulse Inferencing - XIAO nRF52840 + MAX4466");

    ei_printf("Inferencing settings:\n");
    ei_printf("\tInterval: %.2f ms.\n", (float)EI_CLASSIFIER_INTERVAL_MS);
    ei_printf("\tFrame size: %d\n", EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE);
    ei_printf("\tSample length: %d ms.\n", EI_CLASSIFIER_RAW_SAMPLE_COUNT / 16);
    ei_printf("\tNo. of classes: %d\n",
        sizeof(ei_classifier_inferencing_categories) /
        sizeof(ei_classifier_inferencing_categories[0]));

    pinMode(CHANGE_CHANNEL, OUTPUT);
    pinMode(BUZZ, OUTPUT);
    digitalWrite(CHANGE_CHANNEL, HIGH);
    digitalWrite(BUZZ, HIGH);

    // force LDO mode to prevent electrical noise
    NRF_POWER->DCDCEN = 0;
    NRF_CLOCK->EVENTS_HFCLKSTARTED = 0;
    NRF_CLOCK->TASKS_HFCLKSTART = 1;
    while (NRF_CLOCK->EVENTS_HFCLKSTARTED == 0) { }

    analogReadResolution(12);
    pinMode(MIC_PIN, INPUT);
    (void)analogRead(MIC_PIN);   // prime SAADC

    run_classifier_init();
    if (microphone_inference_start(EI_CLASSIFIER_SLICE_SIZE) == false) {
        ei_printf("ERR: Could not allocate audio buffer (size %d)\n",
                    EI_CLASSIFIER_RAW_SAMPLE_COUNT);
        return;
    }
}

void loop()
{
    send_update();

    microphone_inference_record();

    signal_t signal;
    signal.total_length = EI_CLASSIFIER_SLICE_SIZE;
    signal.get_data = &microphone_audio_signal_get_data;
    ei_impulse_result_t result = {0};

    EI_IMPULSE_ERROR r = run_classifier_continuous(&signal, &result, debug_nn);
    if (r != EI_IMPULSE_OK) {
        ei_printf("ERR: Failed to run classifier (%d)\n", r);
        return;
    }    

    if (result.classification[RIGHT_LABEL].value > RIGHT_THRESHOLD) {
        send_right();
        ei_printf("Sending right\n");
    } else if (result.classification[LEFT_LABEL].value > LEFT_THRESHOLD) {
        send_left();
        ei_printf("Sending left\n");
    } else if (result.classification[STOP_LABEL].value > STOP_THRESHOLD) {
        send_both();
        ei_printf("Sending both\n");
    }
}

// ---------------------------------------------------------------
// EI microphone glue (canonical double-buffer pattern)
// ---------------------------------------------------------------

static bool microphone_inference_start(uint32_t n_samples)
{
    inference.buffers[0] = (signed short *)malloc(n_samples * sizeof(signed short));
    if (inference.buffers[0] == NULL) return false;

    inference.buffers[1] = (signed short *)malloc(n_samples * sizeof(signed short));
    if (inference.buffers[1] == NULL) {
        free(inference.buffers[0]);
        return false;
    }

    inference.buf_select = 0;
    inference.buf_count  = 0;
    inference.n_samples  = n_samples;
    inference.buf_ready  = 0;

    timer_setup(EI_CLASSIFIER_FREQUENCY);
    record_ready = true;
    timer_start();
    return true;
}

static bool microphone_inference_record(void)
{
    while (inference.buf_ready == 0) {
        delay(1);
        send_update();
    }
    inference.buf_ready = 0;
    return true;
}

static int microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr)
{
    return numpy::int16_to_float(
        &inference.buffers[inference.buf_select ^ 1][offset],
        out_ptr, length);
}

static void microphone_inference_end(void)
{
    timer_stop();
    record_ready = false;
    free(inference.buffers[0]);
    free(inference.buffers[1]);
}

#if !defined(EI_CLASSIFIER_SENSOR) || EI_CLASSIFIER_SENSOR != EI_CLASSIFIER_SENSOR_MICROPHONE
#error "Invalid model for current sensor."
#endif
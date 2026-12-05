// ECG replay test for the ESP32-S3: receive one 10 s, 12-lead ECG over USB serial,
// run the Edge Impulse model on it, print the class probabilities.
//
// Laptop -> board : the byte 'E', then 1000 x 12 int16 little-endian values in microvolts,
//                   100 Hz, interleaved per time step (I, II, III, aVR, aVL, aVF, V1..V6, next step ...).
// Board -> laptop : "RES,<dsp_ms>,<nn_ms>,<label>=<prob>,..." (one line per ECG)
//
// The same code is used for both tracks; only the #include line differs:
//   ecg_replay_a.ino -> <ecg-track-a_inferencing.h>  (diagnosis, 100 Hz, 17 combination classes)
//   ecg_replay_b.ino -> <ecg-track-b_inferencing.h>  (rhythm, 50 Hz, 6 classes)
#include <ecg-track-a_inferencing.h>

static const int SRC_HZ = 100;    // what the laptop sends
static const int SRC_LEN = 1000;  // 10 s
static const int LEADS = 12;
static_assert(EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME == LEADS, "model expects 12 leads");
static_assert(SRC_HZ % EI_CLASSIFIER_FREQUENCY == 0, "model rate must divide 100 Hz");
static const int STEP = SRC_HZ / EI_CLASSIFIER_FREQUENCY;  // 1 (track A) or 2 (track B)

static int16_t raw[SRC_LEN * LEADS];                          // 24 KB received ECG
static float features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];    // model input (microvolts, float)

static int get_data(size_t offset, size_t length, float *out) {
  memcpy(out, features + offset, length * sizeof(float));
  return 0;
}

void setup() {
  Serial.setRxBufferSize(8192);
  Serial.begin(921600);
  Serial.setTimeout(5000);
  delay(200);
  Serial.printf("READY,%s,hz=%d,samples=%d,labels=%d\n", EI_CLASSIFIER_PROJECT_NAME,
                EI_CLASSIFIER_FREQUENCY, EI_CLASSIFIER_RAW_SAMPLE_COUNT, EI_CLASSIFIER_LABEL_COUNT);
}

void loop() {
  if (!Serial.available()) return;
  if (Serial.read() != 'E') return;

  size_t want = sizeof(raw);
  size_t got = Serial.readBytes(reinterpret_cast<char *>(raw), want);
  if (got != want) {
    Serial.printf("ERR,short_read,%u/%u\n", (unsigned)got, (unsigned)want);
    return;
  }

  // Track B runs at 50 Hz: average each pair of 100 Hz samples (simple low-pass + decimate).
  for (int i = 0; i < EI_CLASSIFIER_RAW_SAMPLE_COUNT; i++) {
    for (int l = 0; l < LEADS; l++) {
      int32_t acc = 0;
      for (int k = 0; k < STEP; k++) acc += raw[(i * STEP + k) * LEADS + l];
      features[i * LEADS + l] = (float)acc / STEP;
    }
  }

  signal_t signal;
  signal.total_length = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE;
  signal.get_data = &get_data;
  ei_impulse_result_t result = {0};
  EI_IMPULSE_ERROR err = run_classifier(&signal, &result, false);
  if (err != EI_IMPULSE_OK) {
    Serial.printf("ERR,classifier,%d\n", (int)err);
    return;
  }

  Serial.printf("RES,%d,%d", result.timing.dsp, result.timing.classification);
  for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    Serial.printf(",%s=%.5f", result.classification[i].label, result.classification[i].value);
  }
  Serial.println();
}

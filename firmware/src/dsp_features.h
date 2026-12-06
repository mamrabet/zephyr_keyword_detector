#ifndef KWS_DSP_FEATURES_H_
#define KWS_DSP_FEATURES_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initialize the CMSIS-DSP real FFT instance for KWS_FFT_SIZE.
 *
 * @return 0 on success, negative errno on failure.
 */
int dsp_features_init(void);

/**
 * @brief Compute a (KWS_NUM_FRAMES x KWS_NUM_MEL_BINS) float32 Log-Mel spectrogram
 *        from a 1-second (KWS_NUM_SAMPLES) int16 PCM buffer.
 *
 * @param pcm         Input raw audio buffer (length KWS_NUM_SAMPLES).
 * @param out_log_mel Output spectrogram buffer (length KWS_NUM_FRAMES * KWS_NUM_MEL_BINS).
 */
void dsp_features_compute_f32(const int16_t *pcm, float *out_log_mel);

/**
 * @brief Quantize a float32 Log-Mel spectrogram into an int8 TFLite input tensor.
 *
 * @param log_mel    Input float32 spectrogram (length KWS_NUM_FRAMES * KWS_NUM_MEL_BINS).
 * @param out_i8     Output int8 tensor buffer (length KWS_NUM_FRAMES * KWS_NUM_MEL_BINS).
 * @param scale      TFLite input quantization scale.
 * @param zero_point TFLite input quantization zero-point.
 */
void dsp_features_quantize_i8(const float *log_mel, int8_t *out_i8,
			      float scale, int32_t zero_point);

#ifdef __cplusplus
}
#endif

#endif /* KWS_DSP_FEATURES_H_ */

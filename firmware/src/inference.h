#ifndef KWS_INFERENCE_H_
#define KWS_INFERENCE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initialize the TFLite Micro interpreter, register ops, and allocate tensors.
 *
 * @return 0 on success, negative errno on failure.
 */
int inference_init(void);

/**
 * @brief Run INT8 inference on a quantized (KWS_NUM_FRAMES x KWS_NUM_MEL_BINS) spectrogram.
 *
 * @param input_i8   Quantized int8 input spectrogram (length KWS_NUM_FRAMES * KWS_NUM_MEL_BINS).
 * @param out_probs  Output dequantized float probabilities (length KWS_NUM_CLASSES).
 * @param out_us     Optional pointer to receive inference latency in microseconds (may be NULL).
 * @return 0 on success, negative errno on failure.
 */
int inference_run(const int8_t *input_i8, float *out_probs, uint32_t *out_us);

/**
 * @brief Return exact tensor arena bytes used by the interpreter (for RAM benchmarking).
 */
size_t inference_arena_used_bytes(void);

/**
 * @brief Return the compiled-in model's input quantization scale.
 */
float inference_input_scale(void);

/**
 * @brief Return the compiled-in model's input quantization zero-point.
 */
int32_t inference_input_zero_point(void);

#ifdef __cplusplus
}
#endif

#endif /* KWS_INFERENCE_H_ */

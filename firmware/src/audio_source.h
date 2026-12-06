#ifndef KWS_AUDIO_SOURCE_H_
#define KWS_AUDIO_SOURCE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initialize the audio transport (currently framed USB-UART RX;
 *        swappable for DMA-backed I2S/PDM microphone later).
 *
 * @return 0 on success, negative errno on failure.
 */
int audio_source_init(void);

/**
 * @brief Block until one complete, checksum-verified 1-second PCM frame arrives.
 *
 * Packet wire format (little-endian):
 *   [0xAA, 0x55] + uint16_t num_samples + (num_samples * 2) PCM bytes + uint16_t sum16
 *
 * @param pcm_out     Destination buffer for int16 PCM samples.
 * @param num_samples Expected sample count (KWS_NUM_SAMPLES = 16000).
 * @return 0 on valid frame, negative errno on protocol/checksum error.
 */
int audio_source_read_frame(int16_t *pcm_out, size_t num_samples);

#ifdef __cplusplus
}
#endif

#endif /* KWS_AUDIO_SOURCE_H_ */

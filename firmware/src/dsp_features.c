#include "dsp_features.h"

#include <errno.h>
#include <math.h>

#include <arm_math.h>
#include <zephyr/sys/util.h>

#include "mel_filterbank.h"
#include "model_config.h"

/* Static scratch buffers (kept in BSS, off the RTOS thread stack). */
static arm_rfft_fast_instance_f32 rfft_inst;
static float frame_buf[KWS_FFT_SIZE];
static float fft_buf[KWS_FFT_SIZE];
static float power_buf[KWS_NUM_FFT_BINS];

int dsp_features_init(void)
{
	/* Point CMSIS-DSP at its internal 512-pt real FFT twiddle tables in Flash. */
	arm_status status = arm_rfft_fast_init_f32(&rfft_inst, KWS_FFT_SIZE);

	return (status == ARM_MATH_SUCCESS) ? 0 : -EINVAL;
}

void dsp_features_compute_f32(const int16_t *pcm, float *out_log_mel)
{
	for (int t = 0; t < KWS_NUM_FRAMES; t++) {
		int start = t * KWS_HOP_LENGTH;

		/* 1. Normalize int16 PCM to [-1.0, +1.0] and apply Hann window to suppress spectral leakage. */
		for (int i = 0; i < KWS_FFT_SIZE; i++) {
			frame_buf[i] = ((float)pcm[start + i] / 32768.0f) * kws_hann_window[i];
		}

		/* 2. Forward real FFT (modifies frame_buf in-place; 0 = forward transform). */
		arm_rfft_fast_f32(&rfft_inst, frame_buf, fft_buf, 0);

		/* 3. Unpack CMSIS-DSP real FFT output into power spectrum (Re^2 + Im^2).
		 *    CMSIS packs DC (bin 0) at fft_buf[0] and Nyquist (bin N/2) at fft_buf[1]. */
		power_buf[0] = fft_buf[0] * fft_buf[0];
		power_buf[KWS_FFT_SIZE / 2] = fft_buf[1] * fft_buf[1];
		for (int k = 1; k < KWS_FFT_SIZE / 2; k++) {
			float re = fft_buf[2 * k];
			float im = fft_buf[2 * k + 1];

			power_buf[k] = re * re + im * im;
		}

		/* 4. Apply sparse triangular Mel filterbank (skips zero weights) and log-compress. */
		for (int m = 0; m < KWS_NUM_MEL_BINS; m++) {
			uint16_t bin_start = kws_mel_start_bin[m];
			uint16_t len = kws_mel_weight_len[m];
			uint16_t off = kws_mel_weight_offset[m];
			float energy = 0.0f;

			for (uint16_t j = 0; j < len; j++) {
				energy += power_buf[bin_start + j] * kws_mel_weights[off + j];
			}

			/* Row-major [61][32] layout matches TFLite Micro's NHWC (1, 61, 32, 1) input. */
			out_log_mel[t * KWS_NUM_MEL_BINS + m] = logf(energy + KWS_LOG_EPSILON);
		}
	}
}

void dsp_features_quantize_i8(const float *log_mel, int8_t *out_i8,
			      float scale, int32_t zero_point)
{
	/* Map float32 Log-Mel values to signed int8 using the model's calibrated scale & zero-point. */
	for (int i = 0; i < KWS_NUM_FRAMES * KWS_NUM_MEL_BINS; i++) {
		int32_t q = (int32_t)lroundf(log_mel[i] / scale) + zero_point;

		out_i8[i] = (int8_t)CLAMP(q, -128, 127);
	}
}

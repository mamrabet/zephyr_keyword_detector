#include <math.h>

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>

#include "dsp_features.h"
#include "led_ctrl.h"
#include "model_config.h"
#include "test_vector.h"

LOG_MODULE_REGISTER(main, LOG_LEVEL_INF);

/* Keep the 7.8 KB spectrogram buffer in static BSS, never on the RTOS thread stack. */
static float log_mel_buf[KWS_NUM_FRAMES * KWS_NUM_MEL_BINS];

int main(void)
{
	int status = dsp_features_init();
	if (status != 0) {
		LOG_ERR("DSP init failed: %d", status);
		return status;
	}

	/* Time full 61-frame Log-Mel extraction using the hardware cycle counter. */
	uint32_t start_cycles = k_cycle_get_32();
	dsp_features_compute_f32(kws_test_pcm, log_mel_buf);
	uint32_t elapsed_us = k_cyc_to_us_floor32(k_cycle_get_32() - start_cycles);

	/* Verify numerical parity against Python's features.py golden reference vector. */
	float max_abs_err = 0.0f;
	for (int i = 0; i < KWS_NUM_FRAMES * KWS_NUM_MEL_BINS; ++i) {
		float abs_err = fabsf(kws_test_expected_log_mel[i] - log_mel_buf[i]);
		if (abs_err > max_abs_err) {
			max_abs_err = abs_err;
		}
	}

	LOG_INF("DSP Elapsed: %u us", elapsed_us);
	LOG_INF("DSP Max Abs Error vs Python: %.6f", (double)max_abs_err);

	return 0;
}

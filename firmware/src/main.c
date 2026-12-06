#include <math.h>

#include <zephyr/kernel.h>
#include <zephyr/debug/thread_analyzer.h>
#include <zephyr/logging/log.h>

#include "dsp_features.h"
#include "inference.h"
#include "led_ctrl.h"
#include "model_config.h"
#include "test_vector.h"

LOG_MODULE_REGISTER(main, LOG_LEVEL_INF);

/* Keep large audio/ML buffers in static BSS, never on the RTOS thread stack. */
static float log_mel_buf[KWS_NUM_FRAMES * KWS_NUM_MEL_BINS];
static int8_t input_i8_buf[KWS_NUM_FRAMES * KWS_NUM_MEL_BINS];
static float probs[KWS_NUM_CLASSES];

int main(void)
{
	int status = led_ctrl_init();
	if (status != 0) {
		LOG_ERR("LED init failed (err %d)", status);
		return status;
	}

	status = dsp_features_init();
	if (status != 0) {
		LOG_ERR("DSP init failed (err %d)", status);
		return status;
	}

	status = inference_init();
	if (status != 0) {
		LOG_ERR("Inference init failed (err %d)", status);
		return status;
	}

	/* 1. Extract and quantize Log-Mel spectrogram from embedded test vector. */
	uint32_t dsp_start = k_cycle_get_32();
	dsp_features_compute_f32(kws_test_pcm, log_mel_buf);
	dsp_features_quantize_i8(log_mel_buf, input_i8_buf,
				 inference_input_scale(),
				 inference_input_zero_point());
	uint32_t dsp_us = k_cyc_to_us_floor32(k_cycle_get_32() - dsp_start);

	/* 2. Run INT8 DS-CNN inference via TFLite Micro + CMSIS-NN. */
	uint32_t inf_us = 0;
	status = inference_run(input_i8_buf, probs, &inf_us);
	if (status != 0) {
		LOG_ERR("Inference failed (err %d)", status);
		return status;
	}

	/* 3. Log class probabilities, latency, and RAM footprint. */
	int best_cls = 0;
	for (int i = 0; i < KWS_NUM_CLASSES; i++) {
		LOG_INF("Probability of %-8s: %.3f",
			kws_class_names[i], (double)probs[i]);
		if (probs[i] > probs[best_cls]) {
			best_cls = i;
		}
	}

	LOG_INF("Predicted: %s (conf=%.3f, expected=%s)",
		kws_class_names[best_cls], (double)probs[best_cls],
		KWS_TEST_EXPECTED_NAME);
	LOG_INF("Latency: DSP=%u us | Inference=%u us | Arena=%zu bytes",
		dsp_us, inf_us, inference_arena_used_bytes());

	/* 4. Update RGB LED only when confidence passes the threshold. */
	if (probs[best_cls] >= KWS_CONFIDENCE_THRESHOLD) {
		switch (best_cls) {
		case 0: /* blue */
			led_ctrl_set(LED_COLOR_BLUE);
			break;
		case 1: /* green */
			led_ctrl_set(LED_COLOR_GREEN);
			break;
		case 2: /* red */
			led_ctrl_set(LED_COLOR_RED);
			break;
		case 3: /* off */
			led_ctrl_set(LED_COLOR_OFF);
			break;
		default: /* unknown / silence: keep current LED state */
			break;
		}
	}

	/* 5. Report exact peak stack usage per thread for benchmarking. */
	thread_analyzer_print(0);

	return 0;
}

#include <zephyr/kernel.h>
#include <zephyr/debug/thread_analyzer.h>
#include <zephyr/logging/log.h>
#include <zephyr/sys/printk.h>

#include "audio_source.h"
#include "dsp_features.h"
#include "inference.h"
#include "led_ctrl.h"
#include "model_config.h"

LOG_MODULE_REGISTER(main, LOG_LEVEL_INF);

/* Keep large audio/ML buffers in static BSS, never on the RTOS thread stack. */
static int16_t pcm_buf[KWS_NUM_SAMPLES];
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

	status = audio_source_init();
	if (status != 0) {
		LOG_ERR("Audio source init failed (err %d)", status);
		return status;
	}

	LOG_INF("FRDM-MCXN947 Keyword Detector ready (arena=%zu B). Waiting for audio frames...",
		inference_arena_used_bytes());

	while (1) {
		/* 1. Sleep at 0% CPU until one checksum-verified 1-second PCM clip arrives. */
		status = audio_source_read_frame(pcm_buf, KWS_NUM_SAMPLES);
		if (status != 0) {
			printk("RESULT error=frame_err code=%d\n", status);
			continue;
		}

		/* 2. Extract and quantize Log-Mel spectrogram on-chip via CMSIS-DSP. */
		uint32_t dsp_start = k_cycle_get_32();
		dsp_features_compute_f32(pcm_buf, log_mel_buf);
		dsp_features_quantize_i8(log_mel_buf, input_i8_buf,
					 inference_input_scale(),
					 inference_input_zero_point());
		uint32_t dsp_us = k_cyc_to_us_floor32(k_cycle_get_32() - dsp_start);

		/* 3. Run INT8 DS-CNN inference via TFLite Micro + CMSIS-NN. */
		uint32_t inf_us = 0;
		status = inference_run(input_i8_buf, probs, &inf_us);
		if (status != 0) {
			printk("RESULT error=inference_err code=%d\n", status);
			continue;
		}

		/* 4. Pick highest-probability class (argmax). */
		int best_cls = 0;
		for (int i = 1; i < KWS_NUM_CLASSES; i++) {
			if (probs[i] > probs[best_cls]) {
				best_cls = i;
			}
		}

		/* 5. Update RGB LED only when confidence passes the threshold. */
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

		/* 6. Send synchronous RESULT line back to ml/host/stream_audio.py. */
		printk("RESULT class=%s conf=%.3f dsp_us=%u inf_us=%u\n",
		       kws_class_names[best_cls], (double)probs[best_cls],
		       dsp_us, inf_us);
	}

	return 0;
}

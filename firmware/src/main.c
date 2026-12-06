#include <string.h>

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

/* 100 ms sliding-window hop (10 Hz; NPU total compute ~22.5 ms leaves 77.5 ms UART margin). */
#define KWS_CHUNK_SAMPLES   1600u
#define KWS_AVG_WINDOW      2     /* Average probabilities over last 2 hops (200 ms) */
#define KWS_COOLDOWN_HOPS   10    /* 10 x 100 ms = 1.0 s refractory period after trigger */

/* Keep large audio/ML buffers in static BSS, never on the RTOS thread stack. */
static int16_t pcm_buf[KWS_NUM_SAMPLES];
static float log_mel_buf[KWS_NUM_FRAMES * KWS_NUM_MEL_BINS];
static int8_t input_i8_buf[KWS_NUM_FRAMES * KWS_NUM_MEL_BINS];
static float probs[KWS_NUM_CLASSES];
static float prob_history[KWS_AVG_WINDOW][KWS_NUM_CLASSES];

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

	LOG_INF("FRDM-MCXN947 Keyword Detector ready (100 ms hop, 2-frame avg, arena=%zu B).",
		inference_arena_used_bytes());

	int hist_idx = 0;
	int cooldown = 0;

	while (1) {
		/* 1. Slide the 1.0 s window left by 100 ms and read the newest 100 ms chunk. */
		memmove(pcm_buf, pcm_buf + KWS_CHUNK_SAMPLES,
			(KWS_NUM_SAMPLES - KWS_CHUNK_SAMPLES) * sizeof(int16_t));

		status = audio_source_read_frame(
			pcm_buf + (KWS_NUM_SAMPLES - KWS_CHUNK_SAMPLES),
			KWS_CHUNK_SAMPLES);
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

		/* 4. Rolling 3-window probability average (suppresses single-frame noise spikes). */
		memcpy(prob_history[hist_idx], probs, sizeof(probs));
		hist_idx = (hist_idx + 1) % KWS_AVG_WINDOW;

		float avg_probs[KWS_NUM_CLASSES] = {0};
		for (int w = 0; w < KWS_AVG_WINDOW; w++) {
			for (int c = 0; c < KWS_NUM_CLASSES; c++) {
				avg_probs[c] += prob_history[w][c];
			}
		}

		int best_cls = 0;
		for (int c = 0; c < KWS_NUM_CLASSES; c++) {
			avg_probs[c] /= (float)KWS_AVG_WINDOW;
			if (avg_probs[c] > avg_probs[best_cls]) {
				best_cls = c;
			}
		}

		/* 5. Trigger RGB LED when smoothed command probability crosses threshold. */
		if (cooldown > 0) {
			cooldown--;
		} else if (best_cls <= 3 && avg_probs[best_cls] >= KWS_CONFIDENCE_THRESHOLD) {
			switch (best_cls) {
			case 0:
				led_ctrl_set(LED_COLOR_BLUE);
				break;
			case 1:
				led_ctrl_set(LED_COLOR_GREEN);
				break;
			case 2:
				led_ctrl_set(LED_COLOR_RED);
				break;
			case 3:
				led_ctrl_set(LED_COLOR_OFF);
				break;
			default:
				break;
			}
			printk("TRIGGER class=%s avg_conf=%.3f\n",
			       kws_class_names[best_cls], (double)avg_probs[best_cls]);
			/* Clear history so the trailing tail of the same word cannot double-trigger. */
			memset(prob_history, 0, sizeof(prob_history));
			cooldown = KWS_COOLDOWN_HOPS;
		}

		/* 6. Emit live smoothed RESULT every 100 ms for host monitoring. */
		printk("RESULT class=%s avg_conf=%.3f dsp_us=%u inf_us=%u\n",
		       kws_class_names[best_cls], (double)avg_probs[best_cls],
		       dsp_us, inf_us);
	}

	return 0;
}

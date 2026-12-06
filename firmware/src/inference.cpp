#include "inference.h"

#include <errno.h>
#include <string.h>

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>

#include <tensorflow/lite/micro/kernels/neutron/neutron.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#if defined(CONFIG_TFLM_NXP_NEUTRON)
#include "tensorflow/lite/micro/kernels/neutron/neutron.h"
#endif

#include "model_config.h"

/*
 * Swap CONFIG_TFLM_NXP_NEUTRON in prj.conf to benchmark CPU vs. NPU on-chip:
 *   #include "model_npu_data.h"    (eIQ Neutron NPU: 15/16 ops offloaded!)
 *   #include "model_tf_data.h"     (M33 CPU CMSIS-NN: 27.6 KB arena, 38-46 ms)
 *   #include "model_torch_data.h"  (M33 CPU CMSIS-NN: 38.9 KB arena, 38.5 ms)
 */
#if defined(CONFIG_TFLM_NXP_NEUTRON)
#include "model_npu_data.h"
#else
#include "model_tf_data.h"
#endif

LOG_MODULE_REGISTER(inference, LOG_LEVEL_INF);

namespace {

/* Static 16-byte-aligned SRAM scratchpad for TFLite Micro (zero malloc). */
constexpr size_t kTensorArenaSize = 64 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

/* Static op resolver & interpreter pointer (lifetime = entire program). */
tflite::MicroMutableOpResolver<12> op_resolver;
tflite::MicroInterpreter *interpreter = nullptr;

} /* namespace */

int inference_init(void)
{
	/* Parse FlatBuffer directly in-place from Flash (zero RAM copy). */
	const tflite::Model *model = tflite::GetModel(g_kws_model_data);
	if (model->version() != TFLITE_SCHEMA_VERSION) {
		LOG_ERR("Model schema version %u != %u",
			model->version(), TFLITE_SCHEMA_VERSION);
		return -EINVAL;
	}

	/* Register only the exact operators used by our DS-CNN to minimize Flash footprint. */
	if (op_resolver.AddConv2D() != kTfLiteOk) return -EINVAL;
	if (op_resolver.AddDepthwiseConv2D() != kTfLiteOk) return -EINVAL;
	if (op_resolver.AddMean() != kTfLiteOk) return -EINVAL;
	if (op_resolver.AddAveragePool2D() != kTfLiteOk) return -EINVAL;
	if (op_resolver.AddFullyConnected() != kTfLiteOk) return -EINVAL;
	if (op_resolver.AddSoftmax() != kTfLiteOk) return -EINVAL;
	if (op_resolver.AddReshape() != kTfLiteOk) return -EINVAL;
	if (op_resolver.AddQuantize() != kTfLiteOk) return -EINVAL;
	if (op_resolver.AddDequantize() != kTfLiteOk) return -EINVAL;
	if (op_resolver.AddPad() != kTfLiteOk) return -EINVAL;
#if defined(CONFIG_TFLM_NXP_NEUTRON)
	/* Register NXP's custom NeutronGraph operator to offload subgraphs to the NPU. */
	if (op_resolver.AddCustom(tflite::GetString_NEUTRON_GRAPH(),
				  tflite::Register_NEUTRON_GRAPH()) != kTfLiteOk) {
		return -EINVAL;
	}
#endif
	op_resolver.AddCustom(tflite::GetString_NEUTRON_GRAPH(),
                      tflite::Register_NEUTRON_GRAPH());

	static tflite::MicroInterpreter static_interpreter(
		model, op_resolver, tensor_arena, kTensorArenaSize);
	interpreter = &static_interpreter;

	/* Plan static tensor memory layout inside tensor_arena once at startup. */
	if (interpreter->AllocateTensors() != kTfLiteOk) {
		LOG_ERR("AllocateTensors() failed");
		return -ENOMEM;
	}

	LOG_INF("Arena Used Bytes: %zu / %zu",
		interpreter->arena_used_bytes(), kTensorArenaSize);
	return 0;
}

int inference_run(const int8_t *input_i8, float *out_probs, uint32_t *out_us)
{
	if (interpreter == nullptr) {
		return -EINVAL;
	}

	/* Copy quantized (61 x 32) int8 spectrogram into TFLite Micro's input tensor. */
	memcpy(interpreter->input(0)->data.int8, input_i8,
	       KWS_NUM_FRAMES * KWS_NUM_MEL_BINS);

	uint32_t start_cycles = k_cycle_get_32();
	TfLiteStatus invoke_status = interpreter->Invoke();
	uint32_t elapsed_us = k_cyc_to_us_floor32(k_cycle_get_32() - start_cycles);

	if (invoke_status != kTfLiteOk) {
		LOG_ERR("Invoke() failed");
		return -EIO;
	}

	/* Dequantize int8 softmax outputs back into [0.0, 1.0] float probabilities. */
	const int8_t *out_i8 = interpreter->output(0)->data.int8;
	for (int i = 0; i < KWS_NUM_CLASSES; ++i) {
		out_probs[i] = (float)(out_i8[i] - KWS_MODEL_OUTPUT_ZERO_POINT) *
			       KWS_MODEL_OUTPUT_SCALE;
	}

	if (out_us != nullptr) {
		*out_us = elapsed_us;
	}

	return 0;
}

size_t inference_arena_used_bytes(void)
{
	return (interpreter != nullptr) ? interpreter->arena_used_bytes() : 0;
}

float inference_input_scale(void)
{
	return KWS_MODEL_INPUT_SCALE;
}

int32_t inference_input_zero_point(void)
{
	return KWS_MODEL_INPUT_ZERO_POINT;
}

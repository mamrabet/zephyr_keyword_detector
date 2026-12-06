#include "audio_source.h"

#include <errno.h>

#include <zephyr/kernel.h>
#include <zephyr/device.h>
#include <zephyr/drivers/uart.h>
#include <zephyr/logging/log.h>
#include <zephyr/sys/ring_buffer.h>

LOG_MODULE_REGISTER(audio_source, LOG_LEVEL_INF);

#define KWS_SYNC_BYTE_0  0xAAu
#define KWS_SYNC_BYTE_1  0x55u
#define RX_RING_BUF_SIZE 8192u

/* Reuse the board's primary console UART (flexcomm4_lpuart4 wired to MCU-Link VCom). */
static const struct device *const uart_dev = DEVICE_DT_GET(DT_CHOSEN(zephyr_console));

/* Lock-free single-producer (ISR) / single-consumer (main thread) ring buffer + wakeup semaphore. */
RING_BUF_DECLARE(rx_ring_buf, RX_RING_BUF_SIZE);
K_SEM_DEFINE(rx_sem, 0, 1);

static void uart_rx_isr(const struct device *dev, void *user_data)
{
	uint8_t buf[64];
	int len;

	ARG_UNUSED(user_data);

	/* Latch UART interrupt status (returns void in Zephyr 4.5+), then drain hardware RX FIFO. */
	uart_irq_update(dev);
	if (uart_irq_rx_ready(dev)) {
		while ((len = uart_fifo_read(dev, buf, sizeof(buf))) > 0) {
			ring_buf_put(&rx_ring_buf, buf, len);
		}
		/* Wake consumer thread; binary semaphore (max=1) safely coalesces bursts. */
		k_sem_give(&rx_sem);
	}
}

static void read_exact_bytes(uint8_t *dst, size_t len)
{
	size_t got = 0;

	while (got < len) {
		uint32_t n = ring_buf_get(&rx_ring_buf, dst + got, len - got);
		if (n > 0) {
			got += n;
		} else {
			/* Ring buffer empty: yield CPU until uart_rx_isr signals new bytes. */
			k_sem_take(&rx_sem, K_FOREVER);
		}
	}
}

int audio_source_init(void)
{
	if (!device_is_ready(uart_dev)) {
		LOG_ERR("Console UART device not ready");
		return -ENODEV;
	}

	int ret = uart_irq_callback_set(uart_dev, uart_rx_isr);
	if (ret < 0) {
		LOG_ERR("Failed to register UART RX callback (err %d)", ret);
		return ret;
	}

	uart_irq_rx_enable(uart_dev);
	return 0;
}

int audio_source_read_frame(int16_t *pcm_out, size_t num_samples)
{
	/* 1. Scan byte-by-byte for sync word [0xAA, 0x55] (handles repeated 0xAA cleanly). */
	uint8_t byte = 0;
	bool saw_aa = false;

	while (true) {
		read_exact_bytes(&byte, 1);
		if (saw_aa && byte == KWS_SYNC_BYTE_1) {
			break;
		}
		saw_aa = (byte == KWS_SYNC_BYTE_0);
	}

	/* 2. Read little-endian uint16_t sample count (endian- and alignment-safe unpacking). */
	uint8_t hdr[2];
	read_exact_bytes(hdr, sizeof(hdr));
	uint16_t rx_samples = (uint16_t)hdr[0] | ((uint16_t)hdr[1] << 8);
	if (rx_samples != num_samples) {
		LOG_WRN("Unexpected sample count: %u (expected %zu)", rx_samples, num_samples);
		return -EMSGSIZE;
	}

	/* 3. Receive full int16 PCM payload (num_samples * 2 bytes). */
	uint8_t *payload = (uint8_t *)pcm_out;
	size_t payload_bytes = num_samples * sizeof(int16_t);
	read_exact_bytes(payload, payload_bytes);

	/* 4. Read and verify 16-bit additive checksum to reject corrupted UART frames. */
	uint8_t cksum_buf[2];
	read_exact_bytes(cksum_buf, sizeof(cksum_buf));
	uint16_t rx_checksum = (uint16_t)cksum_buf[0] | ((uint16_t)cksum_buf[1] << 8);

	uint32_t sum = 0;
	for (size_t i = 0; i < payload_bytes; i++) {
		sum += payload[i];
	}

	uint16_t calc_checksum = (uint16_t)(sum & 0xFFFFu);
	if (calc_checksum != rx_checksum) {
		LOG_WRN("Checksum mismatch: got 0x%04x, calc 0x%04x", rx_checksum, calc_checksum);
		return -EBADMSG;
	}

	return 0;
}

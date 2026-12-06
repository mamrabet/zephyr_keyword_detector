#include "led_ctrl.h"

#include <errno.h>

#include <zephyr/drivers/gpio.h>
#include <zephyr/logging/log.h>

LOG_MODULE_REGISTER(led_ctrl, LOG_LEVEL_INF);

/* Pull GPIO port, pin, and active-low flags from our custom Devicetree overlay aliases. */
static const struct gpio_dt_spec red_led   = GPIO_DT_SPEC_GET(DT_ALIAS(kws_led_red), gpios);
static const struct gpio_dt_spec green_led = GPIO_DT_SPEC_GET(DT_ALIAS(kws_led_green), gpios);
static const struct gpio_dt_spec blue_led  = GPIO_DT_SPEC_GET(DT_ALIAS(kws_led_blue), gpios);

int led_ctrl_init(void)
{
	int ret;

	if (!gpio_is_ready_dt(&red_led) || !gpio_is_ready_dt(&blue_led) ||
	    !gpio_is_ready_dt(&green_led)) {
		LOG_ERR("RGB LED GPIO devices not ready");
		return -ENODEV;
	}

	/* Configure all channels logically OFF (Zephyr handles GPIO_ACTIVE_LOW automatically). */
	ret = gpio_pin_configure_dt(&red_led, GPIO_OUTPUT_INACTIVE);
	if (ret < 0) {
		LOG_ERR("Failed to configure RED LED (err %d)", ret);
		return ret;
	}

	ret = gpio_pin_configure_dt(&green_led, GPIO_OUTPUT_INACTIVE);
	if (ret < 0) {
		LOG_ERR("Failed to configure GREEN LED (err %d)", ret);
		return ret;
	}

	ret = gpio_pin_configure_dt(&blue_led, GPIO_OUTPUT_INACTIVE);
	if (ret < 0) {
		LOG_ERR("Failed to configure BLUE LED (err %d)", ret);
		return ret;
	}

	return 0;
}

int led_ctrl_set(enum led_color color)
{
	int r = (color == LED_COLOR_RED)   ? 1 : 0;
	int g = (color == LED_COLOR_GREEN) ? 1 : 0;
	int b = (color == LED_COLOR_BLUE)  ? 1 : 0;

	int ret = gpio_pin_set_dt(&red_led, r);
	if (ret < 0) {
		return ret;
	}

	ret = gpio_pin_set_dt(&green_led, g);
	if (ret < 0) {
		return ret;
	}

	return gpio_pin_set_dt(&blue_led, b);
}

const char *led_ctrl_color_name(enum led_color color)
{
	switch (color) {
	case LED_COLOR_OFF:
		return "off";
	case LED_COLOR_RED:
		return "red";
	case LED_COLOR_GREEN:
		return "green";
	case LED_COLOR_BLUE:
		return "blue";
	default:
		return "unknown";
	}
}

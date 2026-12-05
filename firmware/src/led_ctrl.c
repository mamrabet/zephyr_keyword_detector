#include <zephyr/kernel.h>
#include <zephyr/drivers/gpio.h>
#include <zephyr/logging/log.h>
#include "led_ctrl.h"

#define SLEEP_TIME_MS   1000
#define RED_LED DT_ALIAS(kws_led_red)
#define GREEN_LED DT_ALIAS(kws_led_green)
#define BLUE_LED DT_ALIAS(kws_led_blue)

static const struct gpio_dt_spec red_led = GPIO_DT_SPEC_GET(RED_LED, gpios);
static const struct gpio_dt_spec green_led = GPIO_DT_SPEC_GET(GREEN_LED, gpios);
static const struct gpio_dt_spec blue_led = GPIO_DT_SPEC_GET(BLUE_LED, gpios);

LOG_MODULE_REGISTER(app, LOG_LEVEL_DBG);

void cycle_led(void){

    int ret;

	if (!gpio_is_ready_dt(&red_led) || !gpio_is_ready_dt(&blue_led) || !gpio_is_ready_dt(&green_led)  ) {
        LOG_ERR("LEDs not ready!");
		return;
	}

	ret = gpio_pin_configure_dt(&red_led, GPIO_OUTPUT_INACTIVE );
	if (ret < 0) {
        LOG_ERR("Error configuring RED led!");
		return;
	}
    ret = gpio_pin_configure_dt(&blue_led, GPIO_OUTPUT_INACTIVE );
	if (ret < 0) {
        LOG_ERR("Error configuring BLUE led!");
		return ;
	}
    ret = gpio_pin_configure_dt(&green_led, GPIO_OUTPUT_INACTIVE );
	if (ret < 0) {
        LOG_ERR("Error configuring GREEN led!");
		return;
	}
    
    
    while (1) {
        gpio_pin_set_dt(&red_led, 1);
        LOG_INF("RED Led is ON");
        k_msleep(SLEEP_TIME_MS);
        gpio_pin_set_dt(&red_led, 0);
        gpio_pin_set_dt(&blue_led, 1);
        LOG_INF("BLUE Led is ON");
        k_msleep(SLEEP_TIME_MS);
        gpio_pin_set_dt(&blue_led, 0);
        gpio_pin_set_dt(&green_led, 1);
        LOG_INF("GREEN Led is ON");
        k_msleep(SLEEP_TIME_MS);
        gpio_pin_set_dt(&green_led, 0);
        k_msleep(SLEEP_TIME_MS);
        LOG_INF("LED is OFF"); 

		
	}



}
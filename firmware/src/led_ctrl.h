#ifndef KWS_LED_CTRL_H_
#define KWS_LED_CTRL_H_

#ifdef __cplusplus
extern "C" {
#endif

enum led_color {
	LED_COLOR_OFF = 0,
	LED_COLOR_RED,
	LED_COLOR_GREEN,
	LED_COLOR_BLUE,
};

/**
 * @brief Initialize the onboard RGB LED GPIOs from Devicetree (all OFF initially).
 *
 * @return 0 on success, negative errno on failure.
 */
int led_ctrl_init(void);

/**
 * @brief Set the onboard RGB LED to a single color (or turn all channels OFF).
 *
 * @param color Desired LED state.
 * @return 0 on success, negative errno on failure.
 */
int led_ctrl_set(enum led_color color);

/**
 * @brief Return a human-readable string name for a led_color enum.
 */
const char *led_ctrl_color_name(enum led_color color);

#ifdef __cplusplus
}
#endif

#endif /* KWS_LED_CTRL_H_ */

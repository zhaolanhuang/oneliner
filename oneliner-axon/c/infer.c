/*
 * Minimal asynchronous-wrapper initialization.
 *
 * The vendor `nrf_axon_nn_model_async_init()` also calls the global-buffer validate
 * routine. Generated models own per-model buffers, so this helper performs only the
 * wrapper/cmd-buffer setup that the async inference path needs.
 */

#include <stddef.h>
#include <string.h>

#include "drivers/axon/nrf_axon_driver.h"
#include "drivers/axon/nrf_axon_nn_infer.h"

nrf_axon_result_e oneliner_axon_async_init(
	nrf_axon_nn_model_async_inference_wrapper_s *wrapper,
	const nrf_axon_nn_compiled_model_s *model)
{
	if (wrapper == NULL || model == NULL) {
		return NRF_AXON_RESULT_NULL_BUFFER;
	}

	memset(wrapper, 0, sizeof(*wrapper));
	wrapper->compiled_model = model;
	nrf_axon_init_command_buffer_info(&wrapper->cmd_buf_info,
		model->cmd_buffer_ptr,
		model->cmd_buffer_len);
	return NRF_AXON_RESULT_SUCCESS;
}

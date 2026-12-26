# SPDX-License-Identifier: Apache-2.0
"""Where a machine is shared the cards are hidden from tests that need none, and vLLM then knows no platform and refuses every config. Its modules keep the
platform that they find when they are loaded, and the tests of this folder load them before their helpers: so it is named here, before both."""

import vllm.platforms as platforms

if platforms.current_platform.is_unspecified():
    from vllm.platforms.cuda import NonNvmlCudaPlatform
    from vllm.platforms.interface import DeviceCapability

    platforms._current_platform = NonNvmlCudaPlatform()
    NonNvmlCudaPlatform.get_device_capability = classmethod(lambda cls, device_id=0: DeviceCapability(7, 0))

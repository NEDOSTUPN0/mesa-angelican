/*
 * Copyright © 2023 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

#include "pvr_bo.h"
#include "pvr_device.h"
#include "pvr_robustness.h"

/* Large enough for the biggest attribute, a vector of four 64-bit values. */
#define PVR_ROBUSTNESS_BUFFER_SIZE 64

VkResult pvr_init_robustness_buffer(struct pvr_device *device)
{
   VkResult result = pvr_bo_alloc(device,
                                  device->heaps.general_heap,
                                  PVR_ROBUSTNESS_BUFFER_SIZE,
                                  16,
                                  PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                                  &device->robustness_buffer);
   if (result != VK_SUCCESS)
      return result;

   /* All components are zero, robustness2 doesn't allow another w for formats
    * that have one. It is added in the shader for the other formats.
    */
   memset(device->robustness_buffer->bo->map, 0, PVR_ROBUSTNESS_BUFFER_SIZE);

   return VK_SUCCESS;
}

void pvr_robustness_buffer_finish(struct pvr_device *device)
{
   pvr_bo_free(device, device->robustness_buffer);
}

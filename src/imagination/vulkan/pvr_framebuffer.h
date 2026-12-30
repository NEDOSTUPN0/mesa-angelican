/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_FRAMEBUFFER_H
#define PVR_FRAMEBUFFER_H

#include <pthread.h>

#include "util/list.h"

#include "vk_object.h"

#include "pvr_limits.h"
#include "pvr_macros.h"

struct pvr_render_target {
   struct pvr_rt_dataset *rt_dataset[PVR_MAX_MULTIVIEW];

   pthread_mutex_t mutex;

   uint32_t valid_mask;
};

/* XCLIPSE: an entry of pvr_device::rt_cache. */
struct pvr_rt_cache_entry {
   uint32_t width;
   uint32_t height;
   uint32_t layers;
   uint32_t sample_count;

   struct pvr_render_target render_target;
};

struct pvr_render_state {
   struct list_head link;

   /* Kept by the device for reuse by later dynamic renders of the same shape
    * (see pvr_rstate_cache_find()); freed when evicted (LRU, unused) or with
    * the device.
    */
   bool cached;
   uint32_t cache_sample_count;
   uint32_t cache_output_regs_count;
   uint32_t cache_tile_buffers_count;
   /* Graphics sub-commands still referencing this cached state; only states
    * with no users can be evicted. Protected by pvr_device::rs_mtx.
    */
   uint32_t cache_users;
   uint64_t cache_last_use;

   uint32_t width;
   uint32_t height;
   uint32_t layers;

   uint32_t width_alignment;
   uint32_t height_alignment;

   /* Derived and other state. */
   struct pvr_suballoc_bo *ppp_state_bo;
   /* PPP state size in dwords. */
   size_t ppp_state_size;

   uint32_t render_targets_count;
   struct pvr_render_target *render_targets;

   uint64_t scratch_buffer_size;
   struct pvr_spm_scratch_buffer *scratch_buffer;

   uint32_t render_count;
   struct pvr_spm_eot_state *spm_eot_state_per_render;
   struct pvr_spm_bgobj_state *spm_bgobj_state_per_render;
};

/* Distance in bytes between the layers of the scratch buffer, 0 if there is
 * only one.
 */
static inline uint64_t
pvr_render_state_scratch_layer_stride(const struct pvr_render_state *rstate)
{
   return rstate->layers > 1 ? rstate->scratch_buffer_size / rstate->layers : 0;
}

struct pvr_framebuffer {
   struct vk_object_base base;

   uint32_t attachment_count;
   struct pvr_image_view **attachments;
   struct pvr_render_state *rstate;
};

struct pvr_device;
struct pvr_renderpass_hwsetup_render;

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(render_state_setup)(
   struct pvr_device *device,
   const VkAllocationCallbacks *pAllocator,
   struct pvr_render_state *rstate,
   uint32_t render_count,
   const struct pvr_renderpass_hwsetup_render *renders);

#   define pvr_arch_render_state_setup PVR_PER_ARCH(render_state_setup)

VkResult PVR_PER_ARCH(ppp_state_create)(struct pvr_device *device,
                                        uint32_t width,
                                        uint32_t height,
                                        struct pvr_suballoc_bo **const bo_out,
                                        size_t *const size_out);
#define pvr_arch_ppp_state_create PVR_PER_ARCH(ppp_state_create)

#endif

void pvr_render_state_cleanup(struct pvr_device *device,
                              const VkAllocationCallbacks *pAllocator,
                              const struct pvr_render_state *rstate);

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_framebuffer,
                               base,
                               VkFramebuffer,
                               VK_OBJECT_TYPE_FRAMEBUFFER)

#endif /* PVR_FRAMEBUFFER_H */

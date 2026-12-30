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

#ifndef PVR_QUERY_H
#define PVR_QUERY_H

#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "vk_object.h"

#include "pvr_common.h"

struct pvr_device;
struct pvr_queue;

/* The USC timer always reads as zero on this hardware and the kernel interface
 * has no timestamp command, so timestamps are the completion times the kernel
 * records in the fences of the jobs submitted before the timestamp command.
 */
struct pvr_timestamp {
   /* sync_file of all the work the timestamp has to wait for, or -1. */
   int fence_fd;
   bool written;
   /* CLOCK_MONOTONIC in ns. Only a lower bound while fence_fd is valid. */
   uint64_t value;
};

struct pvr_query_pool {
   struct vk_object_base base;

   /* Stride of result_buffer to get to the start of the results for the next
    * Phantom.
    */
   uint32_t result_stride;

   VkQueryType query_type;
   uint32_t query_count;
   uint32_t query_report_count;

   /* Bytes between consecutive queries' results in result_buffer. */
   uint32_t result_elem_stride;

   struct pvr_suballoc_bo *result_buffer;
   struct pvr_suballoc_bo *availability_buffer;

   /* Timestamp pools only. */
   simple_mtx_t timestamps_lock;
   struct pvr_timestamp *timestamps;
};

/* Query operations done by the CPU when the command buffer is submitted. */
enum pvr_query_op_type {
   PVR_QUERY_OP_TIMESTAMP_WRITE,
   PVR_QUERY_OP_TIMESTAMP_RESET,
   PVR_QUERY_OP_TIMESTAMP_COPY,
};

struct pvr_query_op {
   enum pvr_query_op_type type;
   /* Process before the job of the sub-command instead of after it. */
   bool before_job;
   struct pvr_query_pool *pool;
   uint32_t first_query;
   uint32_t query_count;

   /* PVR_QUERY_OP_TIMESTAMP_COPY: snapshot read by the copy program. */
   VkQueryResultFlags flags;
   struct pvr_suballoc_bo *copy_bo;
};

/* Layout of the timestamp snapshot: PVR_TIMESTAMP_COPY_DWORDS per query,
 * followed by one availability dword per query.
 */
#define PVR_TIMESTAMP_COPY_DWORDS 4U

VkResult pvr_queue_process_query_ops(struct pvr_queue *queue,
                                     const struct util_dynarray *ops,
                                     bool before_job);

struct pvr_query_info {
   enum pvr_query_type type;

   struct {
      bool is_dynamic_render : 1;
      bool is_suspend : 1;
   };

   union {
      struct {
         uint32_t num_query_indices;
         struct pvr_suballoc_bo *index_bo;
         uint32_t num_queries;
         struct pvr_suballoc_bo *availability_bo;
      } availability_write;

      struct {
         VkQueryPool query_pool;
         uint32_t first_query;
         uint32_t query_count;
      } reset_query_pool;

      struct {
         VkQueryPool query_pool;
         uint32_t first_query;
         uint32_t query_count;
         VkBuffer dst_buffer;
         VkDeviceSize dst_offset;
         VkDeviceSize stride;
         VkQueryResultFlags flags;
         /* Timestamp pools: the snapshot to copy from. */
         struct pvr_suballoc_bo *timestamp_bo;
      } copy_query_results;
   };
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_query_pool,
                               base,
                               VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(device_create_compute_query_programs)(
   struct pvr_device *device);

#   define pvr_arch_device_create_compute_query_programs \
      PVR_PER_ARCH(device_create_compute_query_programs)

void PVR_PER_ARCH(device_destroy_compute_query_programs)(
   struct pvr_device *device);

#   define pvr_arch_device_destroy_compute_query_programs \
      PVR_PER_ARCH(device_destroy_compute_query_programs)

#endif

#endif /* PVR_QUERY_H*/

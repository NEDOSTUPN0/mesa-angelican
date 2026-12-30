#pragma once

#include "zink_types.h"

bool
zink_lower_primitive_id(nir_shader *s, nir_variable_mode mode, unsigned slot);

void *
zink_empty_replay_elements(struct pipe_context *pctx);

struct replay_bindings {
   struct pipe_image_view images[ZINK_MAX_SHADER_IMAGES];
   unsigned num_images, image_slots;
   struct pipe_constant_buffer ubos[PIPE_MAX_CONSTANT_BUFFERS];
   struct pipe_shader_buffer ssbos[PIPE_MAX_SHADER_BUFFERS];
   struct pipe_sampler_view *views[PIPE_MAX_SAMPLERS];
   void *samplers[PIPE_MAX_SAMPLERS];
   unsigned num_ubos, num_ssbos, num_views, num_samplers;
   unsigned writable, ubo_slots, ssbo_slots, texture_slots;
   mesa_shader_stage stage;
};

void
bind_replay_resources(struct pipe_context *pctx, struct zink_shader *shader,
                      struct replay_bindings *saved, mesa_shader_stage dst);

void
restore_replay_resources(struct pipe_context *pctx, struct replay_bindings *saved);

void
zink_reference_replay_draw(struct zink_context *ctx, const struct pipe_draw_info *info,
                           const struct pipe_draw_indirect_info *indirect,
                           const struct pipe_vertex_buffer *buffers, unsigned count);

bool
zink_preprocess_draw(struct zink_context *ctx, const struct pipe_draw_info *info,
                     unsigned drawid, const struct pipe_draw_indirect_info *indirect,
                     const struct pipe_draw_start_count_bias *draws, unsigned count,
                     const struct pipe_vertex_buffer *buffers, unsigned num_buffers,
                     bool unowned);

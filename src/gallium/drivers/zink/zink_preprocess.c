#include "zink_preprocess.h"
#include "zink_batch.h"
#include "zink_context.h"
#include "zink_resource.h"
#include "zink_screen.h"
#include "nir_builder.h"
#include "nir_xfb_info.h"
#include "util/u_draw.h"
#include "util/u_inlines.h"
#include "util/u_prim.h"
#include "tessellator/p_tessellator.h"

#ifndef NDEBUG
static bool
batch_owns_buffer(const struct zink_batch_state *bs, const struct zink_resource *res)
{
   const struct zink_batch_obj_list *list = res->base.b.flags & PIPE_RESOURCE_FLAG_SPARSE ?
      &bs->sparse_objs : res->obj->bo->mem ? &bs->real_objs : &bs->slab_objs;
   for (unsigned i = list->num_buffers; i; i--)
      if (list->objs[i - 1] == res->obj)
         return true;
   return false;
}
#endif

static void
reference_buffer(struct zink_context *ctx, struct pipe_resource *buffer, bool write)
{
   if (!buffer || buffer->target != PIPE_BUFFER)
      return;
   struct zink_resource *res = zink_resource(buffer);
   zink_batch_reference_resource(ctx, res);
   zink_batch_resource_usage_set(ctx->bs, res, write, true);
   assert(zink_resource_usage_matches(res, ctx->bs));
   assert(batch_owns_buffer(ctx->bs, res));
}

static void
reference_stage_buffers(struct zink_context *ctx, mesa_shader_stage stage, bool bindless)
{
   for (unsigned i = 0; i < ctx->di.num_ubos[stage]; i++)
      reference_buffer(ctx, ctx->ubos[stage][i].buffer, false);
   for (unsigned i = 0; i < ctx->di.num_ssbos[stage]; i++)
      reference_buffer(ctx, ctx->ssbos[stage][i].buffer, ctx->writable_ssbos[stage] & BITFIELD_BIT(i));
   for (unsigned i = 0; i < ctx->di.num_sampler_views[stage]; i++) {
      struct pipe_sampler_view *view = ctx->sampler_views[stage][i];
      if (view)
         reference_buffer(ctx, view->texture, false);
   }
   for (unsigned i = 0; i < ctx->di.num_images[stage]; i++) {
      struct pipe_image_view *view = &ctx->image_views[stage][i].base;
      reference_buffer(ctx, view->resource, view->access & PIPE_IMAGE_ACCESS_WRITE);
   }
   if (bindless) {
      for (unsigned i = 0; i < 2; i++) {
         util_dynarray_foreach(&ctx->di.bindless[i].resident, struct zink_bindless_descriptor *, bd)
            reference_buffer(ctx, (*bd)->pres, (*bd)->access & PIPE_IMAGE_ACCESS_WRITE);
      }
   }
}

void
zink_reference_replay_draw(struct zink_context *ctx, const struct pipe_draw_info *info,
                           const struct pipe_draw_indirect_info *indirect,
                           const struct pipe_vertex_buffer *buffers, unsigned count)
{
   for (unsigned i = 0; i < count; i++)
      if (!buffers[i].is_user_buffer)
         reference_buffer(ctx, buffers[i].buffer.resource, false);
   if (info->index_size && !info->has_user_indices)
      reference_buffer(ctx, info->index.resource, false);
   if (indirect) {
      reference_buffer(ctx, indirect->buffer, false);
      reference_buffer(ctx, indirect->indirect_draw_count, false);
      if (indirect->count_from_stream_output) {
         struct zink_so_target *target = zink_so_target(indirect->count_from_stream_output);
         reference_buffer(ctx, target->counter_buffer, false);
      }
   }
   for (unsigned i = 0; i < ctx->num_so_targets; i++) {
      struct zink_so_target *target = zink_so_target(ctx->so_targets[i]);
      if (target) {
         reference_buffer(ctx, target->base.buffer, true);
         reference_buffer(ctx, target->counter_buffer, true);
      }
   }
   struct zink_shader *vs = ctx->gfx_stages[MESA_SHADER_VERTEX];
   struct zink_shader *fs = ctx->gfx_stages[MESA_SHADER_FRAGMENT];
   reference_stage_buffers(ctx, MESA_SHADER_VERTEX, vs && vs->info.uses_bindless);
   if (fs)
      reference_stage_buffers(ctx, MESA_SHADER_FRAGMENT, fs->info.uses_bindless);
}

struct vertex {
   uint32_t slot[VARYING_SLOT_TESS_MAX][4];
};

struct stream {
   unsigned primitive_base;
   struct pipe_shader_buffer gpu;
   uint32_t *ends;
   struct vertex *v;
   uint32_t *indices;
   unsigned count, index_count;
   enum mesa_prim mode;
};

struct job {
   uint32_t input, output, primitive, invocation;
   uint32_t vertex, instance, first, base_instance;
   uint32_t draw, patch, indexed, count;
   float coord[3];
   uint32_t ends;
};

struct lowering {
   mesa_shader_stage stage;
   nir_def *base, *input, *output, *binding;
   nir_variable *cursor;
   unsigned max_vertices;
   bool failed;
};

static void
add_buffer(nir_shader *s)
{
   struct glsl_struct_field field = {
      .name = "words",
      .type = glsl_array_type(glsl_uint_type(), 0, 4),
   };
   const struct glsl_type *type =
      glsl_interface_type(&field, 1, GLSL_INTERFACE_PACKING_STD430, false, "Preprocess");
   nir_variable *var = nir_variable_create(s, nir_var_mem_ssbo, type, "preprocess");
   var->interface_type = type;
   var->data.binding = var->data.driver_location = s->info.num_ssbos++;
}

static nir_def *
read_job(nir_builder *b, struct lowering *l, unsigned offset, unsigned n)
{
   return nir_load_ssbo(b, n, 32, l->binding, nir_iadd_imm(b, l->base, offset),
                        .align_mul = 4);
}

static nir_def *
record_address(nir_builder *b, nir_def *base, nir_def *index, unsigned count)
{
   nir_def *safe = nir_umin(b, index, nir_imm_int(b, count - 1));
   return nir_iadd(b, base, nir_imul_imm(b, safe, sizeof(struct vertex)));
}

static bool
lower_stage(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lowering *l = data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = NULL;
   unsigned n = intr->num_components;
   bool tcs = l->stage == MESA_SHADER_TESS_CTRL;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_output:
   case nir_intrinsic_load_per_vertex_output:
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output: {
      bool store = intr->intrinsic == nir_intrinsic_store_output ||
                   intr->intrinsic == nir_intrinsic_store_per_vertex_output;
      bool input = intr->intrinsic == nir_intrinsic_load_input ||
                   intr->intrinsic == nir_intrinsic_load_per_vertex_input;
      bool per_vertex = intr->intrinsic == nir_intrinsic_load_per_vertex_input ||
                        intr->intrinsic == nir_intrinsic_load_per_vertex_output ||
                        intr->intrinsic == nir_intrinsic_store_per_vertex_output;
      unsigned loc = nir_intrinsic_io_semantics(intr).location;
      if (input && l->stage == MESA_SHADER_VERTEX)
         loc = nir_intrinsic_base(intr);
      unsigned comp = nir_intrinsic_component(intr);
      unsigned bits = store ? intr->src[0].ssa->bit_size : intr->def.bit_size;
      if (loc >= VARYING_SLOT_TESS_MAX || bits != 32 || comp + n > 4) {
         l->failed = true;
         return false;
      }
      nir_def *base = input ? l->input : l->output;
      if (per_vertex) {
         nir_def *idx = intr->src[store].ssa;
         if (input) {
            nir_def *limit = read_job(b, l, offsetof(struct job, patch), 1);
            idx = nir_umin(b, idx, nir_iadd_imm(b, limit, -1));
         }
         base = record_address(b, base, idx, input ? 32 : l->max_vertices);
      } else if (!input && l->cursor) {
         base = record_address(b, base, nir_load_var(b, l->cursor), l->max_vertices);
      }
      nir_def *offset = intr->src[store + per_vertex].ssa;
      bool levels = l->stage != MESA_SHADER_VERTEX &&
                    (loc == VARYING_SLOT_TESS_LEVEL_OUTER || loc == VARYING_SLOT_TESS_LEVEL_INNER);
      unsigned stride = levels ? 4 : 16;
      unsigned max = levels ? 4 - n - comp : VARYING_SLOT_TESS_MAX - loc - 1;
      nir_def *relative = nir_imul_imm(b, nir_umin(b, offset, nir_imm_int(b, max)), stride);
      nir_def *addr = nir_iadd(b, base, nir_iadd_imm(b, relative, loc * 16 + comp * 4));
      if (store) {
         nir_store_ssbo(b, intr->src[0].ssa, l->binding, addr,
                        .write_mask = nir_intrinsic_write_mask(intr), .align_mul = 4,
                        .access = tcs ? ACCESS_COHERENT : 0);
      } else {
         value = nir_load_ssbo(b, n, 32, l->binding, addr, .align_mul = 4,
                               .access = tcs && !input ? ACCESS_COHERENT : 0);
      }
      break;
   }
   case nir_intrinsic_emit_vertex: {
      if (!l->cursor || nir_intrinsic_stream_id(intr)) {
         l->failed = true;
         return false;
      }
      nir_def *next = nir_umin(b, nir_iadd_imm(b, nir_load_var(b, l->cursor), 1),
                              nir_imm_int(b, l->max_vertices));
      nir_store_var(b, l->cursor, next, 1);
      nir_store_ssbo(b, next, l->binding, nir_iadd_imm(b, l->base, offsetof(struct job, count)),
                     .align_mul = 4);
      break;
   }
   case nir_intrinsic_end_primitive: {
      if (!l->cursor || nir_intrinsic_stream_id(intr)) {
         l->failed = true;
         return false;
      }
      nir_def *count = nir_load_var(b, l->cursor);
      nir_def *last = nir_umin(b, nir_iadd_imm(b, count, -1), nir_imm_int(b, l->max_vertices - 1));
      nir_def *ends = read_job(b, l, offsetof(struct job, ends), 1);
      nir_store_ssbo(b, nir_b2i32(b, nir_ine_imm(b, count, 0)), l->binding,
                     nir_iadd(b, ends, nir_imul_imm(b, last, 4)), .align_mul = 4);
      break;
   }
   case nir_intrinsic_barrier:
      if (!tcs)
         return false;
      nir_intrinsic_set_memory_modes(intr, nir_var_mem_ssbo);
      nir_intrinsic_set_memory_scope(intr, SCOPE_WORKGROUP);
      nir_intrinsic_set_memory_semantics(intr, NIR_MEMORY_ACQ_REL);
      return true;
   case nir_intrinsic_load_tess_coord:
      value = read_job(b, l, offsetof(struct job, coord), 3);
      break;
   case nir_intrinsic_load_tess_level_outer:
   case nir_intrinsic_load_tess_level_inner: {
      bool outer = intr->intrinsic == nir_intrinsic_load_tess_level_outer;
      unsigned slot = outer ? VARYING_SLOT_TESS_LEVEL_OUTER : VARYING_SLOT_TESS_LEVEL_INNER;
      value = nir_load_ssbo(b, outer ? 4 : 2, 32, l->binding,
                            nir_iadd_imm(b, l->input, slot * 16), .align_mul = 4);
      break;
   }
   case nir_intrinsic_load_invocation_id:
      value = tcs ? nir_load_local_invocation_index(b) :
                    read_job(b, l, offsetof(struct job, invocation), 1);
      break;
   case nir_intrinsic_load_primitive_id:
      value = read_job(b, l, offsetof(struct job, primitive), 1);
      break;
   case nir_intrinsic_load_patch_vertices_in:
      value = read_job(b, l, offsetof(struct job, patch), 1);
      break;
   case nir_intrinsic_load_vertex_id:
      value = read_job(b, l, offsetof(struct job, vertex), 1);
      break;
   case nir_intrinsic_load_vertex_id_zero_base:
      value = nir_isub(b, read_job(b, l, offsetof(struct job, vertex), 1),
                       read_job(b, l, offsetof(struct job, first), 1));
      break;
   case nir_intrinsic_load_instance_id:
      value = read_job(b, l, offsetof(struct job, instance), 1);
      break;
   case nir_intrinsic_load_base_instance:
      value = read_job(b, l, offsetof(struct job, base_instance), 1);
      break;
   case nir_intrinsic_load_first_vertex:
      value = read_job(b, l, offsetof(struct job, first), 1);
      break;
   case nir_intrinsic_load_is_indexed_draw:
      value = read_job(b, l, offsetof(struct job, indexed), 1);
      break;
   case nir_intrinsic_load_base_vertex:
      value = nir_bcsel(b, nir_ine_imm(b, read_job(b, l, offsetof(struct job, indexed), 1), 0),
                        read_job(b, l, offsetof(struct job, first), 1), nir_imm_int(b, 0));
      break;
   case nir_intrinsic_load_draw_id:
      value = read_job(b, l, offsetof(struct job, draw), 1);
      break;
   default:
      return false;
   }
   if (value)
      nir_def_rewrite_uses(&intr->def, value);
   nir_instr_remove(&intr->instr);
   return true;
}

static nir_shader *
compute_stage(struct zink_shader *shader, unsigned vertices)
{
   nir_shader *s = nir_shader_clone(NULL, shader->non_fs.preprocess);
   mesa_shader_stage stage = s->info.stage;
   if (zink_debug & ZINK_DEBUG_NIR)
      nir_print_shader(s, stderr);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   struct lowering l = { .stage = stage, .max_vertices = vertices };
   s->info.stage = MESA_SHADER_COMPUTE;
   s->info.prev_stage = s->info.next_stage = MESA_SHADER_NONE;
   memset(&s->info.cs, 0, sizeof(s->info.cs));
   s->info.workgroup_size[0] = stage == MESA_SHADER_TESS_CTRL ? vertices : 1;
   s->info.workgroup_size[1] = s->info.workgroup_size[2] = 1;
   s->info.has_transform_feedback_varyings = false;
   s->xfb_info = NULL;
   l.binding = nir_imm_int(&b, s->info.num_ssbos);
   add_buffer(s);
   l.base = nir_imul_imm(&b, nir_channel(&b, nir_load_workgroup_id(&b), 0), sizeof(struct job));
   l.input = read_job(&b, &l, offsetof(struct job, input), 1);
   l.output = read_job(&b, &l, offsetof(struct job, output), 1);
   if (stage == MESA_SHADER_TESS_EVAL)
      nir_store_ssbo(&b, read_job(&b, &l, offsetof(struct job, primitive), 1), l.binding,
                     nir_iadd_imm(&b, l.output, VARYING_SLOT_PRIMITIVE_ID * 16), .align_mul = 4);
   if (stage == MESA_SHADER_GEOMETRY) {
      l.cursor = nir_local_variable_create(impl, glsl_uint_type(), "cursor");
      nir_store_var(&b, l.cursor, nir_imm_int(&b, 0), 1);
   }
   nir_shader_intrinsics_pass(s, lower_stage, nir_metadata_control_flow, &l);
   if (l.failed) {
      ralloc_free(s);
      return NULL;
   }
   s->num_inputs = s->num_outputs = 0;
   s->info.io_lowered = false;
   nir_lower_vars_to_ssa(s);
   nir_opt_dce(s);
   nir_shader_gather_info(s, impl);
   nir_validate_shader(s, "pre-raster compute");
   return s;
}

static bool
dispatch(struct zink_context *ctx, struct zink_shader *shader,
         struct job *jobs, unsigned count, const struct vertex *input,
         unsigned num_inputs, struct vertex *output, unsigned vertices, struct stream *gpu)
{
   struct pipe_context *p = &ctx->base;
   struct zink_screen *screen = zink_screen(p->screen);
   unsigned slot = shader->non_fs.preprocess->info.num_ssbos;
   size_t header = sizeof(*jobs) * count;
   size_t metadata = header + (gpu && gpu->ends ? sizeof(uint32_t) * count * vertices : 0);
   size_t start = align64(metadata + sizeof(*input) * num_inputs,
                          screen->info.props.limits.minStorageBufferOffsetAlignment);
   size_t size = start + sizeof(*output) * count * vertices;
   if (!count || slot >= PIPE_MAX_SHADER_BUFFERS)
      return false;
   if (size > MIN2(screen->info.props.limits.maxStorageBufferRange, 32u << 20) ||
       count > screen->info.props.limits.maxComputeWorkGroupCount[0]) {
      if (count == 1 || gpu)
         return false;
      unsigned half = count / 2;
      unsigned split = jobs[half].input;
      unsigned end = jobs[half - 1].input + MAX2(jobs[half - 1].patch, 1);
      if (end > num_inputs || split >= num_inputs)
         return false;
      for (unsigned i = half; i < count; i++)
         jobs[i].input -= split;
      return dispatch(ctx, shader, jobs, half, input, end, output, vertices, NULL) &&
             dispatch(ctx, shader, jobs + half, count - half, input + split,
                      num_inputs - split, output + (size_t)half * vertices, vertices, NULL);
   }
   nir_shader *nir = compute_stage(shader, vertices);
   if (!nir)
      return false;
   struct pipe_grid_info grid = {
      .work_dim = 1, .block = { nir->info.workgroup_size[0], 1, 1 },
      .grid = { count, 1, 1 },
   };
   struct pipe_compute_state state = { .ir_type = PIPE_SHADER_IR_NIR, .prog = nir };
   void *cs = p->create_compute_state(p, &state);
   if (!cs)
      return false;
   struct pipe_shader_buffer buffer = {
      .buffer_size = size,
      .buffer = pipe_buffer_create(p->screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT, size),
   };
   bool ok = false;
   if (!buffer.buffer)
      goto done;
   struct pipe_transfer *transfer = NULL;
   uint8_t *map = pipe_buffer_map(p, buffer.buffer, PIPE_MAP_WRITE, &transfer);
   if (!map)
      goto done;
   for (unsigned i = 0; i < count; i++) {
      jobs[i].input = metadata + jobs[i].input * sizeof(*input);
      jobs[i].ends = header + i * vertices * sizeof(uint32_t);
      jobs[i].output = start + i * vertices * sizeof(*output);
   }
   memcpy(map, jobs, header);
   memset(map + header, 0, metadata - header);
   memcpy(map + metadata, input, num_inputs * sizeof(*input));
   memset(map + start, 0, size - start);
   pipe_buffer_unmap(p, transfer);

   void *old = ctx->curr_compute;
   mesa_shader_stage stage = MESA_SHADER_COMPUTE;
   struct replay_bindings bindings;
   p->bind_compute_state(p, cs);
   bind_replay_resources(p, shader, &bindings, stage);
   struct pipe_shader_buffer saved = ctx->ssbos[stage][slot];
   unsigned writable = (ctx->writable_ssbos[stage] >> slot) & 1;
   p->set_shader_buffers(p, stage, slot, 1, &buffer, 1);
   reference_stage_buffers(ctx, stage, shader->info.uses_bindless);
   assert(batch_owns_buffer(ctx->bs, zink_resource(buffer.buffer)));
   p->launch_grid(p, &grid);
   if (ctx->emulated_counts) {
      static const unsigned counters[] = {
         [MESA_SHADER_VERTEX] = PIPE_STAT_QUERY_VS_INVOCATIONS,
         [MESA_SHADER_TESS_CTRL] = PIPE_STAT_QUERY_HS_INVOCATIONS,
         [MESA_SHADER_TESS_EVAL] = PIPE_STAT_QUERY_DS_INVOCATIONS,
         [MESA_SHADER_GEOMETRY] = PIPE_STAT_QUERY_GS_INVOCATIONS,
      };
      ctx->emulated_counts[counters[shader->info.stage]] += count;
   }
   p->memory_barrier(p, PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_MAPPED_BUFFER |
                        PIPE_BARRIER_IMAGE | PIPE_BARRIER_TEXTURE);
   p->set_shader_buffers(p, stage, slot, 1, &saved, writable);
   restore_replay_resources(p, &bindings);
   p->bind_compute_state(p, old);

   if (gpu) {
      gpu->gpu.buffer_offset = start;
      gpu->gpu.buffer_size = size - start;
      pipe_resource_reference(&gpu->gpu.buffer, buffer.buffer);
      if (!gpu->ends) {
         ok = true;
         goto done;
      }
   }
   map = pipe_buffer_map_range(p, buffer.buffer, 0, gpu ? metadata : size, PIPE_MAP_READ, &transfer);
   if (map) {
      if (gpu) {
         memcpy(jobs, map, header);
         memcpy(gpu->ends, map + header, metadata - header);
      } else {
         memcpy(output, map + start, size - start);
      }
      pipe_buffer_unmap(p, transfer);
      ok = true;
   }
done:
   pipe_resource_reference(&buffer.buffer, NULL);
   p->delete_compute_state(p, cs);
   return ok;
}

static bool
fetch_vertices(struct zink_context *ctx, struct vertex *input, struct job *jobs,
               unsigned count)
{
   struct zink_vertex_elements_state *state = ctx->element_state;
   if (!state)
      return false;
   if (state->has_decomposed_attrs && (zink_debug & ZINK_DEBUG_NOGS))
      fprintf(stderr, "zink: emugs: decomposed input\n");
   for (unsigned a = 0; a < state->replay_count; a++) {
      const struct pipe_vertex_element *elem = &state->replay_elements[a];
      unsigned slot = elem->vertex_buffer_index;
      unsigned offset = elem->src_offset;
      unsigned stride = elem->src_stride;
      enum pipe_format format = elem->src_format;
      if (slot >= ctx->vertex_buffers_count || format == PIPE_FORMAT_NONE)
         return false;
      struct pipe_vertex_buffer *vb = &ctx->vertex_buffers[slot];
      struct pipe_resource *res = vb->buffer.resource;
      struct pipe_transfer *transfer = NULL;
      if (!res || vb->is_user_buffer)
         return false;
      uint8_t *map = pipe_buffer_map(&ctx->base, res, PIPE_MAP_READ, &transfer);
      if (!map)
         return false;
      unsigned divisor = elem->instance_divisor;
      for (unsigned i = 0; i < count; i++) {
         unsigned index = divisor ? jobs[i].base_instance + jobs[i].instance / divisor :
                                    jobs[i].vertex;
         uint64_t address = (uint64_t)vb->buffer_offset + offset + (uint64_t)stride * index;
         if (address + util_format_get_blocksize(format) <= res->width0)
            util_format_read_4(format, input[i].slot[a], 0, map + address, 0, 0, 0, 1, 1);
      }
      pipe_buffer_unmap(&ctx->base, transfer);
   }
   return true;
}

static bool replay(struct zink_context *, struct stream *, struct zink_shader *);
static void free_stream(struct stream *);
static bool run_geometry(struct zink_context *, struct stream *);

static bool
flush_domain(struct zink_context *ctx, struct job *jobs, struct vertex *control,
             unsigned cp, struct stream *out)
{
   struct zink_shader *tes = ctx->gfx_stages[MESA_SHADER_TESS_EVAL];
   unsigned base = jobs[0].input;
   for (unsigned i = 0; i < out->count; i++)
      jobs[i].input -= base;
   unsigned inputs = jobs[out->count - 1].input + cp;
   bool geometry = !!ctx->gfx_stages[MESA_SHADER_GEOMETRY];
   if (geometry) {
      out->v = calloc(out->count, sizeof(*out->v));
      if (!out->v)
         return false;
   }
   if (!dispatch(ctx, tes, jobs, out->count, control + base, inputs, out->v, 1, geometry ? NULL : out))
      return false;
   bool ok = geometry ? run_geometry(ctx, out) : replay(ctx, out, tes);
   pipe_resource_reference(&out->gpu.buffer, NULL);
   free(out->v);
   out->v = NULL;
   out->count = out->index_count = 0;
   return ok;
}

static bool
run_tess(struct zink_context *ctx, struct vertex *vs, unsigned count,
         struct stream *out)
{
   struct zink_shader *tes = ctx->gfx_stages[MESA_SHADER_TESS_EVAL];
   struct zink_shader *tcs = ctx->gfx_stages[MESA_SHADER_TESS_CTRL];
   unsigned patch = ctx->gfx_pipeline_state.dyn_state2.vertices_per_patch;
   unsigned patches = count / patch;
   unsigned cp = tcs ? tcs->info.tess.tcs_vertices_out : patch;
   if (!patches)
      return true;
   if (!cp || cp > 32 || patches > UINT_MAX / cp)
      return false;
   struct vertex *control = vs;
   bool ok = false;
   struct job *jobs = NULL;
   struct pipe_tessellator *tess = NULL;
   if (tcs) {
      control = calloc(patches * cp, sizeof(*control));
      jobs = calloc(patches, sizeof(*jobs));
      if (!control || !jobs)
         goto done;
      for (unsigned i = 0; i < patches; i++) {
         jobs[i].input = i * patch;
         jobs[i].patch = patch;
         jobs[i].primitive = out->primitive_base + i;
      }
      if (!dispatch(ctx, tcs, jobs, patches, vs, count, control, cp, NULL))
         goto done;
      free(jobs);
      jobs = NULL;
   }
   const shader_info *si = &tes->info;
   enum mesa_prim mode = u_tess_prim_from_shader(si->tess._primitive_mode);
   enum pipe_tess_spacing spacing =
      si->tess.spacing == TESS_SPACING_FRACTIONAL_ODD ? PIPE_TESS_SPACING_FRACTIONAL_ODD :
      si->tess.spacing == TESS_SPACING_FRACTIONAL_EVEN ? PIPE_TESS_SPACING_FRACTIONAL_EVEN :
                                                        PIPE_TESS_SPACING_EQUAL;
   tess = p_tess_init(mode, spacing, si->tess.ccw, si->tess.point_mode);
   if (!tess)
      goto done;
   out->mode = si->tess.point_mode ? MESA_PRIM_POINTS :
               mode == MESA_PRIM_LINES ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES;
   unsigned capacity = 0, index_capacity = 0;
   for (unsigned i = 0; i < patches; i++) {
      struct vertex *first = &control[i * cp];
      struct pipe_tessellation_factors levels = {0};
      if (!tcs) {
         memcpy(first->slot[VARYING_SLOT_TESS_LEVEL_OUTER], ctx->default_outer_level, 16);
         memcpy(first->slot[VARYING_SLOT_TESS_LEVEL_INNER], ctx->default_inner_level, 8);
      }
      memcpy(levels.outer_tf, first->slot[VARYING_SLOT_TESS_LEVEL_OUTER], 16);
      memcpy(levels.inner_tf, first->slot[VARYING_SLOT_TESS_LEVEL_INNER], 8);
      struct pipe_tessellator_data data;
      p_tessellate(tess, &levels, &data);
      if (!data.num_indices)
         continue;
      if (out->count && (out->count + data.num_domain_points > 8192 ||
                         (i + 1) * cp - jobs[0].input > 8192) &&
          !flush_domain(ctx, jobs, control, cp, out))
         goto done;
      if (capacity < out->count + data.num_domain_points) {
         capacity = MAX2(2 * capacity, out->count + data.num_domain_points);
         void *tmp = realloc(jobs, capacity * sizeof(*jobs));
         if (!tmp)
            goto done;
         jobs = tmp;
      }
      if (index_capacity < out->index_count + data.num_indices) {
         index_capacity = MAX2(2 * index_capacity, out->index_count + data.num_indices);
         void *tmp = realloc(out->indices, index_capacity * sizeof(*out->indices));
         if (!tmp)
            goto done;
         out->indices = tmp;
      }
      for (unsigned j = 0; j < data.num_indices; j++)
         out->indices[out->index_count++] = out->count + data.indices[j];
      for (unsigned j = 0; j < data.num_domain_points; j++) {
         float u = data.domain_points_u[j], v = data.domain_points_v[j];
         jobs[out->count++] = (struct job) {
            .input = i * cp, .patch = cp, .primitive = out->primitive_base + i,
            .coord = {u, v, mode == MESA_PRIM_TRIANGLES ? 1.0f - u - v : 0.0f},
         };
      }
   }
   ok = !out->count || flush_domain(ctx, jobs, control, cp, out);
done:
   if (tess)
      p_tess_destroy(tess);
   if (tcs)
      free(control);
   free(jobs);
   return ok;
}

static unsigned
primitive_index(enum mesa_prim mode, unsigned prim, unsigned vertex, unsigned count)
{
   switch (mode) {
   case MESA_PRIM_LINE_LOOP:
      return (prim + vertex) % count;
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return prim + vertex;
   case MESA_PRIM_TRIANGLE_STRIP:
      return prim + ((prim & 1) && vertex < 2 ? 1 - vertex : vertex);
   case MESA_PRIM_TRIANGLE_FAN:
      return vertex ? prim + vertex : 0;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY: {
      unsigned start = 2 * prim;
      unsigned order[] = { start, prim ? start - 2 : 1, start + 2,
                           start + (start + 7 < count ? 6 : 5), start + 4, start + 3 };
      static const unsigned odd[] = {2, 1, 0, 5, 4, 3};
      return order[prim & 1 ? odd[vertex] : vertex];
   }
   default:
      return prim * u_prim_vertex_count(mode)->min + vertex;
   }
}

static bool
geometry_batch(struct zink_context *ctx, struct stream *in, struct stream *out,
               unsigned first, unsigned prims)
{
   struct zink_shader *gs = ctx->gfx_stages[MESA_SHADER_GEOMETRY];
   unsigned n = gs->info.gs.vertices_in, max = gs->info.gs.vertices_out;
   unsigned invocations = gs->info.gs.invocations;
   unsigned count = prims * invocations;
   struct vertex *input = calloc(prims * n, sizeof(*input));
   struct job *jobs = calloc(count, sizeof(*jobs));
   out->mode = gs->info.gs.output_primitive;
   out->count = count * max;
   out->ends = calloc(out->count, sizeof(*out->ends));
   out->indices = calloc(2 * out->count, sizeof(*out->indices));
   bool ok = false;
   if (!input || !jobs || !out->ends || !out->indices)
      goto done;
   for (unsigned i = 0; i < prims; i++) {
      for (unsigned k = 0; k < n; k++) {
         unsigned idx = primitive_index(in->mode, first + i, k, in->index_count);
         if (idx >= in->index_count || in->indices[idx] >= in->count)
            goto done;
         input[i * n + k] = in->v[in->indices[idx]];
      }
      for (unsigned j = 0; j < invocations; j++) {
         unsigned id = i * invocations + j;
         jobs[id].input = i * n;
         jobs[id].primitive = ctx->gfx_stages[MESA_SHADER_TESS_EVAL] ?
            input[i * n].slot[VARYING_SLOT_PRIMITIVE_ID][0] : in->primitive_base + first + i;
         jobs[id].invocation = j;
         jobs[id].patch = n;
      }
   }
   if (!dispatch(ctx, gs, jobs, count, input, prims * n, NULL, max, out))
      goto done;
   for (unsigned i = 0; i < count; i++) {
      if (jobs[i].count > max)
         goto done;
      unsigned length = 0;
      for (unsigned j = 0; j < jobs[i].count; j++) {
         unsigned idx = i * max + j;
         length++;
         if (out->ends[idx] || j + 1 == jobs[i].count) {
            if (ctx->emulated_counts)
               ctx->emulated_counts[PIPE_STAT_QUERY_GS_PRIMITIVES] +=
                  u_prims_for_vertices(out->mode, length);
            length = 0;
         }
         out->indices[out->index_count++] = idx;
         if (out->mode != MESA_PRIM_POINTS && (out->ends[idx] || j + 1 == jobs[i].count))
            out->indices[out->index_count++] = UINT32_MAX;
      }
   }
   ok = true;
done:
   free(input);
   free(jobs);
   return ok;
}

static bool
run_geometry(struct zink_context *ctx, struct stream *in)
{
   struct zink_shader *gs = ctx->gfx_stages[MESA_SHADER_GEOMETRY];
   unsigned records = gs->info.gs.vertices_out * gs->info.gs.invocations;
   if (!records || !gs->info.gs.vertices_in)
      return false;
   unsigned limit = MAX2(1, 8192 / MAX2(records, gs->info.gs.vertices_in));
   unsigned total = u_prims_for_vertices(in->mode, in->index_count);
   for (unsigned first = 0; first < total;) {
      struct stream out = {0};
      unsigned n = MIN2(limit, total - first);
      bool ok = geometry_batch(ctx, in, &out, first, n) && replay(ctx, &out, gs);
      free_stream(&out);
      if (!ok)
         return false;
      first += n;
   }
   return true;
}

static nir_shader *
copy_shader(nir_shader *last, unsigned primitive_id)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, last->options,
                                                  "pre-raster copy");
   nir_shader *s = b.shader;
   s->info.io_lowered = true;
   s->info.next_stage = MESA_SHADER_FRAGMENT;
   s->info.clip_distance_array_size = last->info.clip_distance_array_size;
   s->info.cull_distance_array_size = last->info.cull_distance_array_size;
   s->info.has_transform_feedback_varyings = last->info.has_transform_feedback_varyings;
   s->info.known_interpolation_qualifiers = last->info.known_interpolation_qualifiers;
   s->info.perspective_varyings = last->info.perspective_varyings;
   s->info.linear_varyings = last->info.linear_varyings;
   memcpy(s->info.xfb_stride, last->info.xfb_stride, sizeof(s->info.xfb_stride));
   add_buffer(s);
   nir_def *base = nir_imul_imm(&b, nir_load_vertex_id(&b), sizeof(struct vertex));
   unsigned written[VARYING_SLOT_TESS_MAX] = {0};
   nir_foreach_block(block, nir_shader_get_entrypoint(last)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         if (sem.location == VARYING_SLOT_PRIMITIVE_ID && !primitive_id)
            continue;
         unsigned count = nir_src_is_const(intr->src[1]) ? 1 : sem.num_slots;
         unsigned offset = nir_src_is_const(intr->src[1]) ? nir_src_as_uint(intr->src[1]) : 0;
         unsigned component = nir_intrinsic_component(intr);
         for (unsigned i = 0; i < count; i++) {
            unsigned loc = nir_intrinsic_io_semantics(intr).location + offset + i;
            if (loc >= VARYING_SLOT_MAX)
               continue;
            unsigned mask = nir_intrinsic_write_mask(intr) & ~(written[loc] >> component);
            if (!mask)
               continue;
            written[loc] |= mask << component;
            sem.location = loc == VARYING_SLOT_PRIMITIVE_ID ? primitive_id : loc;
            sem.num_slots = 1;
            sem.gs_streams = 0;
            if (loc == VARYING_SLOT_PRIMITIVE_ID)
               sem.no_varying = false;
            nir_def *addr = nir_iadd_imm(&b, base, 16 * loc + 4 * component);
            nir_def *value = nir_load_ssbo(&b, intr->num_components, 32, nir_imm_int(&b, 0),
                                           addr, .align_mul = 4);
            nir_store_output(&b, value, nir_imm_int(&b, 0), .component = component,
                             .write_mask = mask, .io_semantics = sem,
                             .src_type = nir_intrinsic_src_type(intr),
                             .io_xfb = nir_intrinsic_io_xfb(intr));
         }
      }
   }
   if (primitive_id && !written[VARYING_SLOT_PRIMITIVE_ID]) {
      nir_def *id = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                  nir_iadd_imm(&b, base, VARYING_SLOT_PRIMITIVE_ID * 16),
                                  .align_mul = 4);
      nir_store_output(&b, id, nir_imm_int(&b, 0), .src_type = nir_type_int32,
                       .io_semantics = { .location = primitive_id, .num_slots = 1 });
   }
   nir_shader_gather_info(s, b.impl);
   nir_recompute_io_bases(s, nir_var_shader_out);
   nir_validate_shader(s, "pre-raster copy");
   return s;
}

static bool
replay(struct zink_context *ctx, struct stream *stream, struct zink_shader *last)
{
   if (!stream->index_count)
      return true;
   struct pipe_context *p = &ctx->base;
   struct zink_shader *vs = ctx->gfx_stages[MESA_SHADER_VERTEX];
   struct zink_shader *gs = ctx->gfx_stages[MESA_SHADER_GEOMETRY];
   struct zink_shader *tcs = ctx->gfx_stages[MESA_SHADER_TESS_CTRL];
   struct zink_shader *tes = ctx->gfx_stages[MESA_SHADER_TESS_EVAL];
   struct zink_shader *fs = ctx->gfx_stages[MESA_SHADER_FRAGMENT];
   unsigned id = 0;
   if (fs && (fs->info.inputs_read & VARYING_BIT_PRIMITIVE_ID)) {
      uint64_t used = fs->info.inputs_read | last->info.outputs_written;
      for (id = VARYING_SLOT_VAR0; id < VARYING_SLOT_MAX; id++)
         if (!(used & BITFIELD64_BIT(id)))
            break;
      if (id == VARYING_SLOT_MAX || !fs->fs.primitive_id_fs)
         return false;
   }
   struct pipe_shader_buffer buffer = stream->gpu;
   if (!buffer.buffer)
      return false;
   unsigned bytes = stream->index_count * sizeof(*stream->indices);
   struct pipe_resource *indices =
      pipe_buffer_create(p->screen, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, bytes);
   if (!indices)
      return false;
   pipe_buffer_write_nooverlap(p, indices, 0, bytes, stream->indices);
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR, .ir.nir = copy_shader(last->non_fs.preprocess, id),
   };
   void *copy = p->create_vs_state(p, &state);
   void *fragment = NULL;
   if (id) {
      state.ir.nir = nir_shader_clone(NULL, fs->fs.primitive_id_fs);
      if (zink_lower_primitive_id(state.ir.nir, nir_var_shader_in, id))
         fragment = p->create_fs_state(p, &state);
      else
         ralloc_free(state.ir.nir);
   }
   void *saved_elements = ctx->element_state;
   void *empty = zink_empty_replay_elements(p);
   bool ok = copy && (!id || fragment) && empty;
   if (!ok)
      goto done;
   struct pipe_shader_buffer old = ctx->ssbos[MESA_SHADER_VERTEX][0];
   unsigned writable = ctx->writable_ssbos[MESA_SHADER_VERTEX] & 1;
   unsigned num = ctx->di.num_ssbos[MESA_SHADER_VERTEX];
   struct pipe_vertex_buffer saved_buffers[PIPE_MAX_ATTRIBS];
   unsigned buffer_count = ctx->vertex_buffers_count;
   bool unowned = ctx->vertex_buffers_unowned;
   memcpy(saved_buffers, ctx->vertex_buffers, buffer_count * sizeof(*saved_buffers));
   if (gs)
      p->bind_gs_state(p, NULL);
   if (tcs)
      p->bind_tcs_state(p, NULL);
   if (tes)
      p->bind_tes_state(p, NULL);
   if (fragment)
      p->bind_fs_state(p, fragment);
   p->bind_vs_state(p, copy);
   p->bind_vertex_elements_state(p, empty);
   p->set_shader_buffers(p, MESA_SHADER_VERTEX, 0, 1, &buffer, 0);
   struct pipe_draw_info info = {
      .mode = stream->mode, .instance_count = 1,
      .index_size = 4, .index.resource = indices,
      .primitive_restart = stream->mode == MESA_PRIM_TRIANGLE_STRIP ||
                           stream->mode == MESA_PRIM_LINE_STRIP,
      .restart_index = UINT32_MAX,
   };
   struct pipe_draw_start_count_bias range = { .count = stream->index_count };
   zink_reference_replay_draw(ctx, &info, NULL, NULL, 0);
   assert(batch_owns_buffer(ctx->bs, zink_resource(buffer.buffer)));
   assert(batch_owns_buffer(ctx->bs, zink_resource(indices)));
   p->draw_vbo(p, &info, 0, NULL, &range, 1);
   ctx->index_buffer = NULL;
   p->set_shader_buffers(p, MESA_SHADER_VERTEX, 0, 1, &old, writable);
   ctx->di.num_ssbos[MESA_SHADER_VERTEX] = num;
   p->bind_vertex_elements_state(p, saved_elements);
   if (unowned)
      zink_set_vertex_buffers_unowned(ctx, buffer_count, saved_buffers);
   else
      p->set_vertex_buffers(p, buffer_count, saved_buffers);
   p->bind_vs_state(p, vs);
   if (tcs)
      p->bind_tcs_state(p, tcs);
   if (tes)
      p->bind_tes_state(p, tes);
   if (gs)
      p->bind_gs_state(p, gs);
   if (fragment)
      p->bind_fs_state(p, fs);
done:
   if (copy)
      p->delete_vs_state(p, copy);
   if (fragment)
      p->delete_fs_state(p, fragment);
   pipe_resource_reference(&indices, NULL);
   return ok;
}

static void
free_stream(struct stream *s)
{
   pipe_resource_reference(&s->gpu.buffer, NULL);
   free(s->ends);
   free(s->indices);
   free(s->v);
}

static bool
run_batch(struct zink_context *ctx, const struct pipe_draw_info *info,
          const struct pipe_draw_start_count_bias *draw, unsigned drawid, unsigned instance,
          unsigned primitive_base, unsigned first_vertex)
{
   unsigned count = draw->count;
   if (!count)
      return true;
   if (count > UINT_MAX / 6)
      return false;
   struct zink_shader **stages = ctx->gfx_stages;
   struct vertex *input = calloc(count, sizeof(*input));
   struct job *jobs = calloc(count, sizeof(*jobs));
   bool restart = info->index_size && info->primitive_restart;
   bool patches = info->mode == MESA_PRIM_PATCHES;
   struct stream vs = { .mode = info->mode, .primitive_base = primitive_base };
   if (restart && !patches)
      vs.mode = stages[MESA_SHADER_GEOMETRY]->info.gs.input_primitive;
   struct stream tess = { .primitive_base = primitive_base };
   vs.v = calloc(count, sizeof(*vs.v));
   vs.indices = calloc(restart ? 6 * count : count, sizeof(*vs.indices));
   struct pipe_transfer *transfer = NULL;
   bool ok = false;
   if (!input || !jobs || !vs.v || !vs.indices)
      goto done;
   const uint8_t *indices = NULL;
   if (info->index_size) {
      uint64_t start = (uint64_t)draw->start * info->index_size;
      unsigned bytes = count * info->index_size;
      if (info->has_user_indices)
         indices = (const uint8_t *)info->index.user + start;
      else if (start + bytes <= info->index.resource->width0)
         indices = pipe_buffer_map_range(&ctx->base, info->index.resource,
                                         start, bytes, PIPE_MAP_READ, &transfer);
      if (!indices)
         goto done;
   }
   unsigned first = 0;
   for (unsigned i = 0; i <= count; i++) {
      unsigned id = draw->start + i;
      if (indices && i < count) {
         id = 0;
         memcpy(&id, indices + i * info->index_size, info->index_size);
      }
      if (i == count || (restart && id == info->restart_index)) {
         unsigned len = vs.count - first;
         if (patches) {
            vs.count -= len % ctx->gfx_pipeline_state.dyn_state2.vertices_per_patch;
         } else if (restart && len) {
            unsigned n = stages[MESA_SHADER_GEOMETRY]->info.gs.vertices_in;
            unsigned prims = u_prims_for_vertices(info->mode, len);
            if (n > 6 || prims > len)
               goto done;
            for (unsigned j = 0; j < prims; j++)
               for (unsigned k = 0; k < n; k++)
                  vs.indices[vs.index_count++] = first + primitive_index(info->mode, j, k, len);
         }
         first = vs.count;
         continue;
      }
      if (!restart)
         vs.indices[vs.index_count++] = vs.count;
      jobs[vs.count] = (struct job) {
         .input = vs.count, .vertex = indices ? id + draw->index_bias : id, .instance = instance,
         .first = indices ? (uint32_t)draw->index_bias : first_vertex,
         .base_instance = info->start_instance, .draw = drawid, .indexed = !!indices,
      };
      vs.count++;
   }
   count = vs.count;
   if (ctx->emulated_counts) {
      ctx->emulated_counts[PIPE_STAT_QUERY_IA_VERTICES] += count;
      ctx->emulated_counts[PIPE_STAT_QUERY_IA_PRIMITIVES] += patches ?
         count / ctx->gfx_pipeline_state.dyn_state2.vertices_per_patch :
         u_prims_for_vertices(vs.mode, vs.index_count);
   }
   if (!count) {
      ok = true;
      goto done;
   }
   if (transfer) {
      pipe_buffer_unmap(&ctx->base, transfer);
      transfer = NULL;
   }
   if (!fetch_vertices(ctx, input, jobs, count) ||
       !dispatch(ctx, stages[MESA_SHADER_VERTEX], jobs, count, input, count, vs.v, 1, NULL))
      goto done;
   free(input);
   input = NULL;
   ok = stages[MESA_SHADER_TESS_EVAL] ? run_tess(ctx, vs.v, count, &tess) :
                                       run_geometry(ctx, &vs);
done:
   if (transfer)
      pipe_buffer_unmap(&ctx->base, transfer);
   free(input);
   free(jobs);
   free_stream(&vs);
   free_stream(&tess);
   return ok;
}

static bool
run_instance(struct zink_context *ctx, const struct pipe_draw_info *info,
             const struct pipe_draw_start_count_bias *draw, unsigned drawid, unsigned instance)
{
   unsigned width;
   unsigned limit = 8192;
   if (info->mode == MESA_PRIM_PATCHES) {
      width = ctx->gfx_pipeline_state.dyn_state2.vertices_per_patch;
      struct zink_shader *tcs = ctx->gfx_stages[MESA_SHADER_TESS_CTRL];
      if (tcs && tcs->info.tess.tcs_vertices_out)
         limit = MIN2(limit, (8192 / tcs->info.tess.tcs_vertices_out) * width);
   } else {
      struct zink_shader *gs = ctx->gfx_stages[MESA_SHADER_GEOMETRY];
      width = info->mode == gs->info.gs.input_primitive ? gs->info.gs.vertices_in : 0;
   }
   if (!width || (info->index_size && info->primitive_restart) || draw->count <= limit)
      return run_batch(ctx, info, draw, drawid, instance, 0, draw->start);
   limit -= limit % width;
   for (unsigned offset = 0; offset < draw->count;) {
      struct pipe_draw_start_count_bias batch = *draw;
      batch.start += offset;
      batch.count = MIN2(limit, draw->count - offset);
      if (!run_batch(ctx, info, &batch, drawid, instance, offset / width, draw->start))
         return false;
      offset += batch.count;
   }
   return true;
}

bool
zink_preprocess_draw(struct zink_context *ctx, const struct pipe_draw_info *info,
                     unsigned drawid, const struct pipe_draw_indirect_info *indirect,
                     const struct pipe_draw_start_count_bias *draws, unsigned count,
                     const struct pipe_vertex_buffer *buffers, unsigned num_buffers,
                     bool unowned)
{
   struct zink_shader *gs = ctx->gfx_stages[MESA_SHADER_GEOMETRY];
   struct zink_shader *tes = ctx->gfx_stages[MESA_SHADER_TESS_EVAL];
   if ((!gs && !tes) || !ctx->gfx_stages[MESA_SHADER_VERTEX] ||
       (tes && (info->mode != MESA_PRIM_PATCHES ||
                !ctx->gfx_pipeline_state.dyn_state2.vertices_per_patch)) ||
       (!tes && info->mode >= MESA_PRIM_PATCHES) || info->index_size > 4 ||
       (gs && gs->info.gs.active_stream_mask > 1))
      return false;
   struct zink_shader *last = gs ? gs : tes;
   if ((last->info.outputs_written & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)) &&
       !ctx->base.screen->caps.vs_layer_viewport)
      return false;
   const VkPhysicalDeviceLimits *limits = &zink_screen(ctx->base.screen)->info.props.limits;
   unsigned slots = MIN2(limits->maxDescriptorSetStorageBuffers,
                         ctx->base.screen->shader_caps[MESA_SHADER_COMPUTE].max_shader_buffers);
   if (zink_debug & ZINK_DEBUG_NOGS)
      slots = MIN2(slots, 4);
   for (unsigned i = 0; i < MESA_SHADER_FRAGMENT; i++) {
      struct zink_shader *shader = ctx->gfx_stages[i];
      if (shader && (!shader->non_fs.preprocess ||
                     (shader->info.uses_bindless && !ctx->base.screen->caps.bindless_texture) ||
                     shader->info.num_images > ctx->base.screen->shader_caps[MESA_SHADER_COMPUTE].max_shader_images ||
                     shader->info.num_ssbos >= slots))
         return false;
   }
   if (unowned)
      zink_set_vertex_buffers_unowned(ctx, num_buffers, buffers);
   struct u_indirect_params *params = NULL;
   struct pipe_draw_start_count_bias feedback = {0};
   if (indirect && indirect->count_from_stream_output) {
      struct zink_so_target *target = zink_so_target(indirect->count_from_stream_output);
      if (!target->counter_buffer_valid)
         return true;
      if (!target->stride || !target->counter_buffer)
         return false;
      struct pipe_transfer *transfer = NULL;
      uint32_t *bytes = pipe_buffer_map_range(&ctx->base, target->counter_buffer,
                                             target->counter_buffer_offset, 4,
                                             PIPE_MAP_READ, &transfer);
      if (!bytes)
         return false;
      feedback.count = *bytes / target->stride;
      pipe_buffer_unmap(&ctx->base, transfer);
      draws = &feedback;
      count = 1;
      indirect = NULL;
   }
   if (indirect) {
      struct pipe_draw_indirect_info bounded = *indirect;
      if (bounded.indirect_draw_count) {
         struct pipe_transfer *transfer = NULL;
         unsigned *limit = pipe_buffer_map_range(&ctx->base, bounded.indirect_draw_count,
                                                 bounded.indirect_draw_count_offset, 4,
                                                 PIPE_MAP_READ, &transfer);
         if (!limit)
            return false;
         bounded.draw_count = MIN2(*limit, bounded.draw_count);
         pipe_buffer_unmap(&ctx->base, transfer);
         bounded.indirect_draw_count = NULL;
      }
      if (!bounded.draw_count)
         return true;
      uint64_t end = (uint64_t)bounded.offset + (info->index_size ? 20 : 16) +
                     (uint64_t)(bounded.draw_count - 1) * bounded.stride;
      if (!bounded.buffer || end > bounded.buffer->width0)
         return false;
      params = util_draw_indirect_read(&ctx->base, info, &bounded, &count);
      if (!params)
         return false;
   }
   bool ok = true;
   for (unsigned i = 0; i < count && ok; i++) {
      const struct pipe_draw_info *di = params ? &params[i].info : info;
      const struct pipe_draw_start_count_bias *draw = params ? &params[i].draw : &draws[i];
      for (unsigned j = 0; j < di->instance_count && ok; j++)
         ok = run_instance(ctx, di, draw, drawid + (params || info->increment_draw_id ? i : 0), j);
   }
   free(params);
   return ok;
}

/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_alu.c
 *
 * \brief PCO NIR per-ALU instruction pass.
 */
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builder_opcodes.h"
#include "compiler/nir/nir_opcodes.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "nir_defines.h"
#include "pco_internal.h"

/**
 * \brief Lowers ALU instructions with float_controls2 decorations.
 *
 * \param[in,out] b NIR builder.
 * \param[in,out] alu ALU instruction to lower.
 * \param[in,out] cb_data additional data.
 * \return True if the pass made progress.
 */
static bool
pco_nir_lower_alu_instr(nir_builder *b, nir_alu_instr *alu, void *cb_data)
{
   if (!nir_alu_instr_is_signed_zero_inf_nan_preserve(alu))
      return false;

   uint32_t old_fp_math_ctrl = b->fp_math_ctrl;
   switch (alu->op) {
   case nir_op_fmax:
   case nir_op_fmin:
      /* All hardware comparison instructions return false if any operand is NaN
       * so a NaN check before is needed.
       * Directly return the other operand if one of the operands is NaN,
       * otherwise return the operation result.
       */
      if (!nir_alu_instr_is_nan_preserve(alu))
         break;

      b->cursor = nir_after_instr(&alu->instr);
      b->fp_math_ctrl = alu->fp_math_ctrl;
      alu->fp_math_ctrl &= ~nir_fp_preserve_nan;

      nir_def *src0_def = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *src1_def = nir_ssa_for_alu_src(b, alu, 1);

      nir_def *fminmax_nan =
         nir_bcsel(b,
                   nir_fisnan(b, src0_def),
                   src1_def,
                   nir_bcsel(b, nir_fisnan(b, src1_def), src0_def, &alu->def));
      nir_def_rewrite_uses_after(&alu->def, fminmax_nan);

      b->fp_math_ctrl = old_fp_math_ctrl;
      return true;

   case nir_op_fsign:
      /* Explicitly check for -0.0 as fsign requires that to be the result in
       * case the input is also -0.0.
       */
      if (!nir_alu_instr_is_signed_zero_preserve(alu))
         break;

      b->fp_math_ctrl = alu->fp_math_ctrl;
      b->cursor = nir_after_instr(&alu->instr);
      nir_def *alu_src = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *fsign_sz = nir_bcsel(b,
                                    nir_feq(b, alu_src, nir_imm_float(b, -0.0)),
                                    nir_imm_float(b, -0.0),
                                    &alu->def);
      alu->fp_math_ctrl &= ~nir_fp_preserve_signed_zero;
      nir_def_rewrite_uses_after(&alu->def, fsign_sz);
      b->fp_math_ctrl = old_fp_math_ctrl;
      return true;

   default:
      break;
   }

   return false;
}

/**
 * \brief Pass that lowers ALU instructions based on special conditions.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_alu(nir_shader *shader)
{
   return nir_shader_alu_pass(shader,
                              pco_nir_lower_alu_instr,
                              nir_metadata_control_flow,
                              NULL);
}

static unsigned lower_small_alu_cb(const nir_instr *instr, UNUSED void *cb_data)
{
   if (instr->type == nir_instr_type_phi) {
      unsigned bits = nir_instr_as_phi((nir_instr *)instr)->def.bit_size;
      return bits == 8 || bits == 16 ? 32 : 0;
   }

   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu((nir_instr *)instr);
   const nir_op_info *info = &nir_op_infos[alu->op];

   /* These only move the value; conversions are lowered separately. */
   if (nir_op_is_vec_or_mov(alu->op) || alu->op == nir_op_bcsel ||
       info->is_conversion) {
      return 0;
   }

   if (nir_alu_type_get_type_size(info->output_type) == 0 &&
       (alu->def.bit_size == 8 || alu->def.bit_size == 16)) {
      return 32;
   }

   /* Comparisons and the like. */
   for (unsigned s = 0; s < info->num_inputs; ++s) {
      if (nir_alu_type_get_type_size(info->input_types[s]) == 0) {
         unsigned bits = nir_src_bit_size(alu->src[s].src);
         return bits == 8 || bits == 16 ? 32 : 0;
      }
   }

   return 0;
}

/**
 * \brief Splits conversions so that only these are left: integers between 8, 16
 * and 32 bits, 16-bit floats from and to 32-bit floats, and anything 32-bit.
 */
static bool
lower_small_conv(nir_builder *b, nir_alu_instr *alu, UNUSED void *cb_data)
{
   const nir_op_info *info = &nir_op_infos[alu->op];

   b->cursor = nir_before_instr(&alu->instr);

   switch (alu->op) {
   case nir_op_unpack_32_2x16_split_x:
      nir_def_replace(&alu->def, nir_u2u16(b, nir_ssa_for_alu_src(b, alu, 0)));
      return true;

   case nir_op_unpack_32_2x16_split_y: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      nir_def_replace(&alu->def, nir_u2u16(b, nir_ushr_imm(b, src, 16)));
      return true;
   }

   case nir_op_pack_32_2x16_split: {
      nir_def *lo = nir_u2u32(b, nir_ssa_for_alu_src(b, alu, 0));
      nir_def *hi = nir_u2u32(b, nir_ssa_for_alu_src(b, alu, 1));
      nir_def_replace(&alu->def, nir_ior(b, lo, nir_ishl_imm(b, hi, 16)));
      return true;
   }

   case nir_op_pack_32_4x8_split: {
      nir_def *res = nir_u2u32(b, nir_ssa_for_alu_src(b, alu, 0));
      for (unsigned c = 1; c < 4; ++c) {
         nir_def *byte = nir_u2u32(b, nir_ssa_for_alu_src(b, alu, c));
         res = nir_ior(b, res, nir_ishl_imm(b, byte, 8 * c));
      }
      nir_def_replace(&alu->def, res);
      return true;
   }

   default:
      break;
   }

   if (!info->is_conversion)
      return false;

   nir_alu_type src_type = nir_alu_type_get_base_type(info->input_types[0]);
   nir_alu_type dst_type = nir_alu_type_get_base_type(info->output_type);
   unsigned src_bits = nir_src_bit_size(alu->src[0].src);
   unsigned dst_bits = alu->def.bit_size;

   /* nir_lower_int64 and nir_lower_doubles take care of these. */
   if (src_bits == 64 || dst_bits == 64)
      return false;

   bool small_src = src_bits == 8 || src_bits == 16;
   bool small_dst = dst_bits == 8 || dst_bits == 16;

   if (!small_src && !small_dst)
      return false;

   /* Same kind on both sides: directly supported. */
   bool src_is_float = src_type == nir_type_float;
   bool dst_is_float = dst_type == nir_type_float;
   if (src_type != nir_type_bool && dst_type != nir_type_bool &&
       src_is_float == dst_is_float) {
      return false;
   }

   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   if (small_src)
      src = nir_convert_to_bit_size(b, src, src_type, 32);

   nir_def *res;
   if (small_dst) {
      nir_rounding_mode rnd = alu->op == nir_op_f2i32_rtne
                                 ? nir_rounding_mode_rtne
                                 : nir_rounding_mode_undef;
      res = nir_type_convert(b, src, src_type, dst_type | 32, rnd);
      res = nir_convert_to_bit_size(b, res, dst_type, dst_bits);
   } else {
      res = nir_build_alu1(b, alu->op, src);
   }

   nir_def_replace(&alu->def, res);
   return true;
}

/**
 * \brief Performs 8 and 16-bit arithmetic with 32 bits.
 *
 * The values are kept in 32-bit registers with undefined upper bits.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_small_types(nir_shader *shader)
{
   bool progress = false;

   NIR_PASS(progress, shader, nir_lower_bit_size, lower_small_alu_cb, NULL);
   NIR_PASS(progress,
            shader,
            nir_shader_alu_pass,
            lower_small_conv,
            nir_metadata_control_flow,
            NULL);

   return progress;
}

static nir_mem_access_size_align
mem_access_size_align_cb(nir_intrinsic_op intrin,
                         uint8_t bytes,
                         UNUSED uint8_t bit_size,
                         uint32_t align_mul,
                         uint32_t align_offset,
                         UNUSED bool offset_is_const,
                         UNUSED enum gl_access_qualifier access,
                         UNUSED const void *cb_data)
{
   const uint32_t align = nir_combined_align(align_mul, align_offset);

   switch (intrin) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_load_scratch: {
      unsigned comps = 1;

      /* Loads that aren't dword-aligned get the dword around each element. */
      if (align >= 4 && intrin != nir_intrinsic_load_shared &&
          intrin != nir_intrinsic_load_push_constant) {
         comps = CLAMP(DIV_ROUND_UP(bytes, 4), 1, 4);
      }

      return (nir_mem_access_size_align){
         .num_components = comps,
         .bit_size = 32,
         .align = 4,
         .shift = nir_mem_access_shift_method_scalar,
      };
   }

   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_store_global: {
      if (align >= 4 && bytes >= 4) {
         return (nir_mem_access_size_align){
            .num_components = MIN2(bytes / 4, 4),
            .bit_size = 32,
            .align = 4,
         };
      }

      unsigned size = align >= 2 && bytes >= 2 ? 2 : 1;
      return (nir_mem_access_size_align){
         .num_components = 1,
         .bit_size = size * 8,
         .align = size,
      };
   }

   /* Registers: smaller stores become atomics. */
   case nir_intrinsic_store_shared:
   case nir_intrinsic_store_scratch:
      return (nir_mem_access_size_align){
         .num_components = 1,
         .bit_size = 32,
         .align = 4,
      };

   default:
      UNREACHABLE("");
   }
}

/* Switches between 2x32-bit and 64-bit addresses for global accesses. */
static bool convert_global_access(nir_builder *b,
                                  nir_intrinsic_instr *intr,
                                  void *cb_data)
{
   const bool *to_64bit = cb_data;
   nir_def *def = NULL;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_global_2x32: {
      if (!*to_64bit)
         return false;

      nir_def *addr = nir_pack_64_2x32(b, intr->src[0].ssa);
      def = nir_load_global(b,
                            intr->def.num_components,
                            intr->def.bit_size,
                            addr,
                            .access = nir_intrinsic_access(intr),
                            .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr));
      break;
   }

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant: {
      if (*to_64bit)
         return false;

      nir_def *addr = nir_unpack_64_2x32(b, intr->src[0].ssa);
      def = nir_load_global_2x32(b,
                                 intr->def.num_components,
                                 intr->def.bit_size,
                                 addr,
                                 .access = nir_intrinsic_access(intr),
                                 .align_mul = nir_intrinsic_align_mul(intr),
                                 .align_offset =
                                    nir_intrinsic_align_offset(intr));
      break;
   }

   case nir_intrinsic_store_global_2x32: {
      if (!*to_64bit)
         return false;

      nir_def *addr = nir_pack_64_2x32(b, intr->src[1].ssa);
      nir_store_global(b,
                       intr->src[0].ssa,
                       addr,
                       .write_mask = nir_intrinsic_write_mask(intr),
                       .access = nir_intrinsic_access(intr),
                       .align_mul = nir_intrinsic_align_mul(intr),
                       .align_offset = nir_intrinsic_align_offset(intr));
      break;
   }

   case nir_intrinsic_store_global: {
      if (*to_64bit)
         return false;

      nir_def *addr = nir_unpack_64_2x32(b, intr->src[1].ssa);
      nir_store_global_2x32(b,
                            intr->src[0].ssa,
                            addr,
                            .write_mask = nir_intrinsic_write_mask(intr),
                            .access = nir_intrinsic_access(intr),
                            .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr));
      break;
   }

   default:
      return false;
   }

   if (def)
      nir_def_rewrite_uses(&intr->def, def);
   nir_instr_remove(&intr->instr);

   return true;
}

/**
 * \brief Splits memory accesses into sizes the hardware supports.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_mem_access(nir_shader *shader)
{
   bool progress = false;
   bool to_64bit = true;

   /* The common pass only knows global accesses with a 64-bit address. */
   NIR_PASS(progress,
            shader,
            nir_shader_intrinsics_pass,
            convert_global_access,
            nir_metadata_control_flow,
            &to_64bit);

   NIR_PASS(progress,
            shader,
            nir_lower_mem_access_bit_sizes,
            &(nir_lower_mem_access_bit_sizes_options){
         .callback = mem_access_size_align_cb,
         .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_global |
                  nir_var_mem_push_const | nir_var_mem_shared |
                  nir_var_function_temp,
         .may_lower_unaligned_stores_to_atomics = true,
      });

   to_64bit = false;
   NIR_PASS(progress,
            shader,
            nir_shader_intrinsics_pass,
            convert_global_access,
            nir_metadata_control_flow,
            &to_64bit);

   return progress;
}

/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_group_instrs.c
 *
 * \brief PCO instruction grouping pass.
 */

#include "hwdef/rogue_hw_defs.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_map.h"
#include "util/macros.h"
#include "util/u_debug.h"

#include <stdbool.h>

/**
 * \brief Calculates the decode-assist value for an instruction group.
 *
 * \param[in] igrp PCO instruction group.
 * \return The decode-assist value.
 */
static inline unsigned calc_da(pco_igrp *igrp)
{
   unsigned da = igrp->enc.len.hdr;
   bool no_srcs_dests = !igrp->enc.len.lower_srcs &&
                        !igrp->enc.len.upper_srcs && !igrp->enc.len.dests;

   switch (igrp->hdr.alutype) {
   case PCO_ALUTYPE_MAIN:
   case PCO_ALUTYPE_BITWISE: {
      pco_foreach_phase_rev (p) {
         if (igrp->hdr.alutype == PCO_ALUTYPE_BITWISE || p > PCO_OP_PHASE_1)
            da += igrp->enc.len.instrs[p];
      }
      break;
   }

   case PCO_ALUTYPE_CONTROL:
      if (no_srcs_dests)
         return 0;

      da += igrp->enc.len.instrs[PCO_OP_PHASE_CTRL];
      break;

   default:
      UNREACHABLE("");
   }

   return da;
}

/**
 * \brief Calculates the lengths for an instruction group.
 *
 * \param[in,out] igrp PCO instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_lengths(pco_igrp *igrp, unsigned *offset_bytes)
{
   unsigned total_length = 0;

   igrp->enc.len.hdr = pco_igrp_hdr_bytes(igrp->variant.hdr);
   total_length += igrp->enc.len.hdr;

   igrp->enc.len.lower_srcs = pco_src_bytes(igrp->variant.lower_src);
   total_length += igrp->enc.len.lower_srcs;

   igrp->enc.len.upper_srcs = pco_src_bytes(igrp->variant.upper_src);
   total_length += igrp->enc.len.upper_srcs;

   igrp->enc.len.iss = pco_iss_bytes(igrp->variant.iss);
   total_length += igrp->enc.len.iss;

   igrp->enc.len.dests = pco_dst_bytes(igrp->variant.dest);
   total_length += igrp->enc.len.dests;

   if (igrp->sop) {
      igrp->enc.len.instrs[PCO_OP_PHASE_0] = PCO_SOP_INSTR_BYTES;
      total_length += PCO_SOP_INSTR_BYTES;
   }

   pco_foreach_phase_in_igrp (igrp, phase) {
      if (igrp->sop)
         break;

      switch (igrp->hdr.alutype) {
      case PCO_ALUTYPE_MAIN:
         if (phase == PCO_OP_PHASE_BACKEND) {
            igrp->enc.len.instrs[phase] =
               pco_backend_bytes(igrp->variant.instr[phase].backend);
         } else {
            igrp->enc.len.instrs[phase] =
               pco_main_bytes(igrp->variant.instr[phase].main);
         }
         break;

      case PCO_ALUTYPE_BITWISE:
         igrp->enc.len.instrs[phase] =
            pco_bitwise_bytes(igrp->variant.instr[phase].bitwise);
         break;

      case PCO_ALUTYPE_CONTROL:
         igrp->enc.len.instrs[phase] =
            pco_ctrl_bytes(igrp->variant.instr[phase].control);
         break;

      default:
         UNREACHABLE("");
      }

      total_length += igrp->enc.len.instrs[phase];
   }

   igrp->enc.len.word_padding = total_length % 2;
   total_length += igrp->enc.len.word_padding;

   igrp->enc.len.total = total_length;

   /* Set igrp header length and decode-assist. */
   igrp->hdr.length = igrp->enc.len.total / 2;
   igrp->hdr.da = calc_da(igrp);

   /* Set offset and update running offset byte count. */
   igrp->enc.offset = *offset_bytes;
   *offset_bytes += igrp->enc.len.total;
}

/**
 * \brief Calculates the alignment padding to be applied to
 *        the last instruction group in the shader.
 *
 * \param[in,out] last_igrp The last instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_align_padding(pco_igrp *last_igrp,
                                      unsigned *offset_bytes)
{
   /* We should never end up with a completely empty shader. */
   assert(last_igrp);

   unsigned total_align = last_igrp->enc.len.total % ROGUE_ICACHE_ALIGN;
   unsigned offset_align = last_igrp->enc.offset % ROGUE_ICACHE_ALIGN;

   if (total_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - total_align;
      *offset_bytes += padding;

      /* Pad the size of the last igrp. */
      last_igrp->enc.len.align_padding += padding;
      last_igrp->enc.len.total += padding;

      /* Update the last igrp header length. */
      last_igrp->hdr.length = last_igrp->enc.len.total / 2;
   }

   if (offset_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - offset_align;
      *offset_bytes += padding;

      /* Pad the groups in front of the last one. The length field has four
       * bits, so a group cannot grow beyond ROGUE_MAX_INSTR_BYTES: what does not
       * fit goes to the groups before it. There is always enough room, as groups
       * that are all full would leave the last one aligned.
       */
      pco_igrp *next = last_igrp;
      while (padding) {
         pco_igrp *igrp = pco_prev_igrp(next);
         assert(igrp);

         /* Everything that follows moves by what is still to be added. */
         next->enc.offset += padding;

         unsigned space = ROGUE_MAX_INSTR_BYTES - igrp->enc.len.total;
         unsigned pad = MIN2(padding, space);

         igrp->enc.len.align_padding += pad;
         igrp->enc.len.total += pad;
         igrp->hdr.length = igrp->enc.len.total / 2;

         padding -= pad;
         next = igrp;
      }
   }
}

/**
 * \brief Converts a PCO instruction to an instruction group.
 *
 * \param[in] b PCO builder.
 * \param[in] instr PCO instruction.
 * \param[out] igrp PCO instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
/* F16SOP instruction bodies captured from the vendor driver; operands are in
 * the regular source/destination encodings that follow.
 *
 * sopconv: S0 = G, S1 = B, S2 = A, S3 = R (F32) -> W0, W1 (F16 pairs).
 * sopblend (premultiplied over): S0 = pixout (U8888), S1 = W0, S2 = W1 of
 * sopconv -> W0 = pixout.
 */
static const uint8_t sop_conv_f32[PCO_SOP_INSTR_BYTES] = {
   0x94, 0x99, 0x99, 0x0f, 0x07, 0x40, 0x42,
   0x23, 0x00, 0x00, 0x0e, 0x99, 0x99, 0xf0,
};

static const uint8_t sop_blend_premul_over[PCO_SOP_INSTR_BYTES] = {
   0x94, 0xbb, 0xbb, 0x0f, 0xf6, 0x7f, 0xa8,
   0xb9, 0xc0, 0x00, 0x0f, 0xa3, 0xb4, 0x00,
};

/* soppck: S0 = W1, S1 = W0 of sopconv -> W0 = U8888. */
static const uint8_t sop_pck_u8888[PCO_SOP_INSTR_BYTES] = {
   0x94, 0x99, 0x99, 0x0f, 0x06, 0x4f, 0xa0,
   0xb1, 0x00, 0x00, 0x00, 0x99, 0x99, 0xf0,
};

/* sopconvmul: S0..S3 = G, B, A, R factors (F32), S4/S5 = texture as F16
 * pairs (BA, RG) -> W0, W1 = texture * factors as F16 pairs.
 */
static const uint8_t sop_convmul_f16_f32[PCO_SOP_INSTR_BYTES] = {
   0x94, 0x0c, 0x1d, 0x00, 0x07, 0x40, 0x42,
   0x23, 0x00, 0x00, 0xae, 0x99, 0x99, 0xf0,
};

static void pco_map_sop_igrp(pco_igrp *igrp, pco_instr *instr)
{
   bool convmul = instr->op == PCO_OP_SOPCONVMUL;
   bool conv = instr->op == PCO_OP_SOPCONV || convmul;

   igrp->hdr.alutype = PCO_ALUTYPE_MAIN;
   igrp->hdr.oporg = PCO_OPORG_P0;
   igrp->hdr.olchk = !conv && pco_instr_get_mod(instr, PCO_OP_MOD_OLCHK);
   igrp->hdr.w1p = conv;
   igrp->hdr.w0p = true;
   igrp->hdr.cc = PCO_CC_E1_ZX;
   igrp->hdr.end = !conv && pco_instr_get_mod(instr, PCO_OP_MOD_END);
   igrp->hdr.atom = false;
   igrp->hdr.rpt = 1;

   list_del(&instr->link);
   igrp->instrs[PCO_OP_PHASE_0] = instr;
   instr->phase = PCO_OP_PHASE_0;
   instr->parent_igrp = igrp;
   ralloc_steal(igrp, instr);

   pco_ref src = instr->src[0];
   pco_ref dest = instr->dest[0];

   if (convmul) {
      pco_ref tex = pco_ref_chans(src, 1);
      dest = pco_ref_chans(dest, 1);

      igrp->srcs.s[0] = instr->src[2];
      igrp->srcs.s[1] = instr->src[3];
      igrp->srcs.s[2] = instr->src[4];
      igrp->srcs.s[3] = instr->src[1];
      igrp->srcs.s[4] = pco_ref_offset(tex, 1);
      igrp->srcs.s[5] = tex;
      igrp->dests.w[0] = dest;
      igrp->dests.w[1] = pco_ref_offset(dest, 1);

      igrp->sop = sop_convmul_f16_f32;
      igrp->variant.hdr = PCO_IGRP_HDR_MAIN_BRIEF;
      igrp->variant.iss = PCO_ISS_NONE;
   } else if (conv) {
      assert(pco_ref_get_chans(dest) == 2);
      dest = pco_ref_chans(dest, 1);

      igrp->srcs.s[0] = instr->src[1];
      igrp->srcs.s[1] = instr->src[2];
      igrp->srcs.s[2] = instr->src[3];
      igrp->srcs.s[3] = instr->src[0];
      igrp->dests.w[0] = dest;
      igrp->dests.w[1] = pco_ref_offset(dest, 1);

      igrp->sop = sop_conv_f32;
      igrp->variant.hdr = PCO_IGRP_HDR_MAIN_BRIEF;
      igrp->variant.iss = PCO_ISS_NONE;
   } else if (instr->op == PCO_OP_SOPPCK) {
      assert(pco_ref_get_chans(src) == 2);
      src = pco_ref_chans(src, 1);

      igrp->srcs.s[0] = pco_ref_offset(src, 1);
      igrp->srcs.s[1] = src;
      igrp->dests.w[0] = dest;

      igrp->sop = sop_pck_u8888;
      igrp->variant.hdr = PCO_IGRP_HDR_MAIN;
      igrp->variant.iss = PCO_ISS_NONE;
   } else {
      assert(pco_ref_get_chans(src) == 2);
      src = pco_ref_chans(src, 1);

      igrp->srcs.s[0] = dest;
      igrp->srcs.s[1] = src;
      igrp->srcs.s[2] = pco_ref_offset(src, 1);
      igrp->dests.w[0] = dest;

      igrp->sop = sop_blend_premul_over;
      igrp->variant.hdr = PCO_IGRP_HDR_MAIN;
      igrp->variant.iss = PCO_ISS_NONE;
   }

   igrp->variant.lower_src = pco_igrp_src_variant(igrp, false);
   igrp->variant.upper_src = pco_igrp_src_variant(igrp, true);
   igrp->variant.dest = pco_igrp_dest_variant(igrp);
}


static inline bool dual_is_fp_op(const pco_instr *instr)
{
   return instr->op == PCO_OP_FADD || instr->op == PCO_OP_FMUL ||
          instr->op == PCO_OP_FMAD;
}

static inline bool dual_plain_ref(pco_ref ref)
{
   return pco_ref_is_reg(ref) && pco_ref_get_chans(ref) == 1;
}

/* An FADD/FMUL/FMAD that can sit in phase 0 or phase 1 of a dual group. */
static bool dual_candidate(const pco_instr *instr)
{
   if (!dual_is_fp_op(instr))
      return false;

   if (pco_instr_get_mod(instr, PCO_OP_MOD_EXEC_CND) != PCO_EXEC_CND_E1_ZX ||
       pco_instr_get_mod(instr, PCO_OP_MOD_RPT) != 1 ||
       pco_instr_get_mod(instr, PCO_OP_MOD_OLCHK) ||
       pco_instr_get_mod(instr, PCO_OP_MOD_END) ||
       pco_instr_get_mod(instr, PCO_OP_MOD_ATOM))
      return false;

   if (instr->num_dests != 1 || !dual_plain_ref(instr->dest[0]))
      return false;

   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (!dual_plain_ref(instr->src[s]))
         return false;

   return true;
}

/* Upper sources: S3 takes any bank, S4/S5 at most 2 bank bits, 8 index bits.
 * Some register classes can only be read through certain sources: legalization
 * checked that for S0-S2, but not for the sources used in phase 1.
 */
static bool dual_upper_srcs_ok(const pco_instr *instr)
{
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (!ref_src_map_valid(instr->src[s], PCO_IO_S3 + s, NULL))
         return false;

   for (unsigned s = 1; s < instr->num_srcs; ++s) {
      if (pco_map_reg_bank_bits(instr->src[s]) > 2 ||
          pco_map_reg_index_bits(instr->src[s]) > 8)
         return false;
   }

   return true;
}

static bool dual_refs_overlap(pco_ref a, pco_ref b)
{
   if (pco_ref_is_idx_reg(a) || pco_ref_is_idx_reg(b))
      return true;

   if (!pco_ref_is_reg(a) || !pco_ref_is_reg(b))
      return false;

   if (a.reg_class != b.reg_class)
      return false;

   unsigned a_end = a.val + pco_ref_get_chans(a);
   unsigned b_end = b.val + pco_ref_get_chans(b);
   return a.val < b_end && b.val < a_end;
}

static bool dual_reads(const pco_instr *instr, pco_ref ref)
{
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (dual_refs_overlap(instr->src[s], ref))
         return true;
   return false;
}

static bool dual_writes(const pco_instr *instr, pco_ref ref)
{
   for (unsigned d = 0; d < instr->num_dests; ++d)
      if (dual_refs_overlap(instr->dest[d], ref))
         return true;
   return false;
}

/* Instructions a phase-1 candidate may be hoisted across: plain ALU work
 * without async results, control flow, predicates or memory effects.
 */
static bool dual_hoistable_across(const pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FLOG:
   case PCO_OP_FLOGCN:
   case PCO_OP_FEXP:
   case PCO_OP_MBYP:
   case PCO_OP_FDSX:
   case PCO_OP_FDSXF:
   case PCO_OP_FDSY:
   case PCO_OP_FDSYF:
   case PCO_OP_BBYP0BM:
   case PCO_OP_BBYP0BM_IMM32:
   case PCO_OP_SCMP:
   case PCO_OP_BCMP:
   case PCO_OP_CSEL:
   case PCO_OP_BCSEL:
   case PCO_OP_FSIGN:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
      break;
   default:
      return false;
   }

   if (pco_instr_get_mod(instr, PCO_OP_MOD_EXEC_CND) != PCO_EXEC_CND_E1_ZX)
      return false;

   for (unsigned d = 0; d < instr->num_dests; ++d)
      if (!pco_ref_is_reg(instr->dest[d]) && !pco_ref_is_null(instr->dest[d]))
         return false;

   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (pco_ref_is_idx_reg(instr->src[s]) || pco_ref_is_drc(instr->src[s]))
         return false;

   return true;
}

#define DUAL_WINDOW 12

/* Finds an instruction after a (within instrs[from..n)) that can be issued
 * in phase 1 alongside a. Sources of a group are read before any of its
 * results are written, so b may overwrite a's sources but must not read a's
 * result.
 */
static int dual_find_partner(pco_instr **instrs,
                             bool *used,
                             unsigned a_idx,
                             unsigned n)
{
   pco_instr *a = instrs[a_idx];

   for (unsigned j = a_idx + 1; j < n && j <= a_idx + DUAL_WINDOW; ++j) {
      if (used[j])
         continue;

      pco_instr *b = instrs[j];

      if (dual_candidate(b) && dual_upper_srcs_ok(b) &&
          !dual_reads(b, a->dest[0]) &&
          !dual_refs_overlap(b->dest[0], a->dest[0])) {
         bool ok = true;
         for (unsigned k = a_idx + 1; k < j && ok; ++k) {
            pco_instr *mid = instrs[k];
            if (used[k])
               continue;
            for (unsigned d = 0; d < mid->num_dests && ok; ++d)
               ok = !dual_reads(b, mid->dest[d]);
            ok = ok && !dual_reads(mid, b->dest[0]) &&
                 !dual_writes(mid, b->dest[0]);
         }

         if (ok)
            return j;
      }

      if (!dual_hoistable_across(b))
         return -1;
   }

   return -1;
}

static unsigned dual_main_variant(pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_FADD:
      return pco_fadd_variant(instr);
   case PCO_OP_FMUL:
      return pco_fmul_variant(instr);
   case PCO_OP_FMAD:
      return pco_fmad_variant(instr);
   default:
      UNREACHABLE("");
   }
}

static void dual_place(pco_igrp *igrp,
                       pco_instr *instr,
                       enum pco_op_phase phase,
                       unsigned src_base,
                       enum pco_io ft,
                       unsigned w)
{
   pco_instr_set_mod(instr, PCO_OP_MOD_OLCHK, 0);
   pco_instr_set_mod(instr, PCO_OP_MOD_EXEC_CND, 0);
   pco_instr_set_mod(instr, PCO_OP_MOD_END, 0);
   pco_instr_set_mod(instr, PCO_OP_MOD_ATOM, 0);
   pco_instr_set_mod(instr, PCO_OP_MOD_RPT, 1);

   list_del(&instr->link);
   igrp->instrs[phase] = instr;
   instr->phase = phase;
   instr->parent_igrp = igrp;
   ralloc_steal(igrp, instr);

   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      igrp->srcs.s[src_base + s] = instr->src[s];
      instr->src[s] = pco_ref_io(PCO_IO_S0 + src_base + s);
      pco_ref_xfer_mods(&instr->src[s], &igrp->srcs.s[src_base + s], true);
   }

   igrp->iss.is[4 + w] = pco_ref_io(ft);
   igrp->dests.w[w] = instr->dest[0];
   instr->dest[0] = pco_ref_io(ft);
   pco_ref_xfer_mods(&instr->dest[0], &igrp->dests.w[w], true);

   igrp->variant.instr[phase].main = dual_main_variant(instr);
}

static void pco_map_dual_igrp(pco_igrp *igrp, pco_instr *a, pco_instr *b)
{
   igrp->hdr.alutype = PCO_ALUTYPE_MAIN;
   igrp->hdr.oporg = PCO_OPORG_P0_P1;
   igrp->hdr.olchk = false;
   igrp->hdr.w0p = true;
   igrp->hdr.w1p = true;
   igrp->hdr.cc = PCO_CC_E1_ZX;
   igrp->hdr.end = false;
   igrp->hdr.atom = false;
   igrp->hdr.rpt = 1;

   dual_place(igrp, a, PCO_OP_PHASE_0, 0, PCO_IO_FT0, 0);
   dual_place(igrp, b, PCO_OP_PHASE_1, 3, PCO_IO_FT1, 1);

   igrp->variant.hdr = pco_igrp_hdr_variant(igrp);
   igrp->variant.lower_src = pco_igrp_src_variant(igrp, false);
   igrp->variant.upper_src = pco_igrp_src_variant(igrp, true);
   igrp->variant.iss = pco_igrp_iss_variant(igrp);
   igrp->variant.dest = pco_igrp_dest_variant(igrp);
}

/* A move onto itself without modifiers (left behind by RA coalescing). */
static bool is_self_move(const pco_instr *instr)
{
   if (instr->op != PCO_OP_MBYP)
      return false;

   if (pco_instr_get_mod(instr, PCO_OP_MOD_EXEC_CND) != PCO_EXEC_CND_E1_ZX ||
       pco_instr_get_mod(instr, PCO_OP_MOD_RPT) != 1 ||
       pco_instr_get_mod(instr, PCO_OP_MOD_OLCHK) ||
       pco_instr_get_mod(instr, PCO_OP_MOD_END) ||
       pco_instr_get_mod(instr, PCO_OP_MOD_ATOM))
      return false;

   pco_ref src = instr->src[0];
   pco_ref dest = instr->dest[0];
   if (!pco_ref_is_reg(src) || !pco_ref_is_reg(dest))
      return false;

   if (src.neg || src.abs || src.flr || src.oneminus || src.clamp)
      return false;

   return src.reg_class == dest.reg_class && src.val == dest.val &&
          pco_ref_get_chans(src) == pco_ref_get_chans(dest);
}

static void pco_instr_to_igrp(pco_builder *b,
                              pco_instr *instr,
                              pco_igrp *igrp,
                              unsigned *offset_bytes)
{
   if (instr->op == PCO_OP_SOPCONV || instr->op == PCO_OP_SOPCONVMUL ||
       instr->op == PCO_OP_SOPBLEND || instr->op == PCO_OP_SOPPCK)
      pco_map_sop_igrp(igrp, instr);
   else
      pco_map_igrp(igrp, instr);
   calc_lengths(igrp, offset_bytes);
   pco_builder_insert_igrp(b, igrp);
}

/**
 * \brief Groups PCO instructions into instruction groups.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_group_instrs(pco_shader *shader)
{
   pco_builder b;
   pco_igrp *igrp = NULL;
   unsigned offset_bytes = 0;

   assert(!shader->is_grouped);

   static int dual_env = -1;
   if (dual_env < 0)
      dual_env = debug_get_bool_option("PCO_NO_DUAL", false);
   bool dual_disabled = dual_env;

   pco_foreach_func_in_shader (func, shader) {
      /* TODO: double check that *start* alignment is satisfied by
       * calc_align_padding when having multiple functions?
       */
      pco_foreach_block_in_func (block, func) {
         b = pco_builder_create(func, pco_cursor_before_block(block));

         unsigned n = 0;
         pco_foreach_instr_in_block (instr, block)
            ++n;

         pco_instr **instrs = rzalloc_array(shader, pco_instr *, MAX2(n, 1));
         bool *used = rzalloc_array(shader, bool, MAX2(n, 1));
         n = 0;
         pco_foreach_instr_in_block_safe (instr, block) {
            bool last = instr->link.next == &block->instrs;
            if (!(n == 0 && last) && is_self_move(instr) && !dual_disabled) {
               list_del(&instr->link);
               continue;
            }
            instrs[n++] = instr;
         }

         for (unsigned i = 0; i < n; ++i) {
            if (used[i])
               continue;

            pco_instr *instr = instrs[i];
            igrp = pco_igrp_create(func);

            int j = -1;
            if (!dual_disabled && dual_candidate(instr))
               j = dual_find_partner(instrs, used, i, n);

            if (j >= 0) {
               used[j] = true;
               pco_map_dual_igrp(igrp, instr, instrs[j]);
               calc_lengths(igrp, &offset_bytes);
               pco_builder_insert_igrp(&b, igrp);
            } else {
               pco_instr_to_igrp(&b, instr, igrp, &offset_bytes);
            }
         }

         ralloc_free(instrs);
         ralloc_free(used);
      }

      /* Ensure the final instruction group has a total size and offset
       * that are a multiple of the icache alignment.
       */
      calc_align_padding(igrp, &offset_bytes);
   }

   shader->is_grouped = true;
   return true;
}

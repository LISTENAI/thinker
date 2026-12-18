#!/usr/bin/env python3
"""
# Just for project-VenusA
# Release Note:
    2025/06/18, change 2.2.21 ARES-BUSRD, CFG0,Add[11:10]
    2025/06/05, change 2.2.26 DPRC, change[21]
    2025/05/29, change 2.2.12 SETI, reg_mode
    2025/05/26, change 2.2.24 DSTM0, Add[1]
    2025/05/09, change 2.2.24 DSTM0, Add[2]
                change 2.2.12 SETI, Add 'seti mnt_mode, clr=0/1'
    2025/04/27, change 2.2.11 SETR, support space in operand
    2025/04/27, correct 2.2.11 SETR, when imm = Positive decimal
                change 2.2.24 DSTM0, add [21]
    2025/04/25, change 2.2.23 MNTS:
                sel=pe,param row/col add value 'div';
                sel=mas0/mas1,param px add value 'iord0'/'iord1';
    2025/04/25, change SETR, split SETR to SETRH + SETRL
    2025/04/25, change SETR/SERL/SETRH, support negative imm16
    2025/04/24, change 2.2.12 SETI, add dma mode to select dma channel
                change 2.2.27 RST, add 2 bits for mtq and hub
    2025/04/22, change 2.2.3 WAIT[16:12][8:7]
    2025/04/21, change 2.2.26 DPRC[2:0],
    2025/04/16, change 2.2.21 ARES-MASTER1,
                change 2.2.23 MNTS sel=mem, add[3]
    2025/04/08, Change 2.2.21 ARES-BUSRS-cfg0[7:9], ARES-master1
                Change 2.2.24 DSTM0[5:4]
    2025/04/08, Change 2.2.23 MNTS[25:21],add mas1 module,
                Change 2.2.27 RST, add mas1 module,
                Change 2.2.21 ARES-busrd, cfg=0, add[7]
                Add 2.2.21 ARES-master1
                Change 2.2.29 Init,add[6]
                Unify 'master'/ 'mas' to 'master0'/ 'mas0', related instructions: mnts sel=mas0; ares mode=master0
    2025/04/07, Change 2.2.26 DPRC[18:19]
    2025/03/31, Change 2.2.25 IOWR[6:4]
    2025/03/31, Unify all 'iow' to 'iowr' include opcode
    2025/03/28, Add 2.2.21 ARES-Busrd and Change 2.2.12 SETI
    2025/03/25, change 2.2.25 IOW[5:4]
    2025/03/24, change 2.2.24 DSTM0ares
    2025/03/05, change 2.2.26 DPRC
    2025/03/05, change 2.2.23 MNTS and 2.2.27 RST
    2025/03/03, change 2.2.21 ARES and 2.2.23 MNTS
    2025/02/27, change 2.2.28 MACRO and 2.2.24 DSTM0
    2025/02/26, change 2.2.28 MACRO and 2.2.29 INIT
"""

import os
import argparse
import io
import re
import glob

# user defined content for the prefix and suffix in hex file
prefix_hex = [
    #    '0x00000000',
    #    'bl #1',
    #    'push {lr}',
]
suffix_hex = [
    #    'pop {lr}',
    #    'b lr',
    #    '0x00000000',
]

# user defined content for the prefix and suffix in .c file
prefix_c = [
    '#include "test.h"\n',
]
suffix_c = [
    '',
]

# user defined content for the prefix and suffix in .h file
prefix_h = [
    '#ifndef __TEST_H__\n'
    '#define __TEST_H__\n\n',
    '#include "stdint.h"\n\n',
]
suffix_h = [
    '\n#endif\n',
]


class InstructionExtension(object):
    IMM_BOTH = 2
    IMM_SIGNED = 1
    IMM_UNSIGNED = 0

    instruction_dict = {
        'memc': 0b100001,
        'mnts': 0b100010,
        'dstm0': 0b100101,
        'ares': 0b100100,
        'iowr': 0b101001,
        'dprc': 0b100110,
        'rst': 0b111000,
        'init': 0b111100,
        'smrk': 0b101010,
        'cmrk': 0b101011,
        'macro': 0b011010,
        'seti': 0b010111,
    }
    instruction_dict_merge = {
        # instructions below may have consecutive ones which require merging before parsing
        'dstm0': 0b100101,
        'macro': 0b011010,
    }

    operand_memc_vals = {
        'one': 0,
        'total': 1,
        'ahb': 0,
        'luna': 1,
        'reg': 1,
    }

    operand_memc_params = [
        # parameters in op without '='
        {
        },
        # parameters in op with '='
        {
            'mode': {'bit': 25, 'val': operand_memc_vals},
            # 'addr': {'bit': 24, 'val': operand_memc_vals},
            'one-enable': {'bit': 11, 'val': operand_memc_vals},
            'dynamic': {'bit': 21, 'val': operand_memc_vals},
            'access': {'bit': 20, 'val': operand_memc_vals},
            'grp7': {'bit': 19, 'val': operand_memc_vals},
            'grp6': {'bit': 18, 'val': operand_memc_vals},
            'grp5': {'bit': 17, 'val': operand_memc_vals},
            'grp4': {'bit': 16, 'val': operand_memc_vals},
            'grp3': {'bit': 15, 'val': operand_memc_vals},
            'grp2': {'bit': 14, 'val': operand_memc_vals},
            'grp1': {'bit': 13, 'val': operand_memc_vals},
            'grp0': {'bit': 12, 'val': operand_memc_vals},
            # 'grp': {'bit': 8, 'val': operand_memc_vals},

            # 'bsel': {'bit': 0, 'val': operand_memc_vals},
        }
    ]

    operand_mnts_module_val = {
        'mas0': 0,
        'slv': 1,
        'pe': 2,
        'iord': 3,
        'iowr': 4,
        'bs': 5,
        'act': 6,
        'mem': 7,
        'cos': 8,
        'mas1': 9,
    }
    operand_mnts_mst_p0_p1_p2_val = {
        'bs': 1,
        'iord0': 2,
        'cos': 3,
        'mem': 4,
        'reg': 5,
        'reg4': 6,
        'iord1': 7,
    }
    operand_mnts_mst_p0_val = {
        'bs': 1,
        'iord': 2,
        'cos': 3,
        'mem': 4,
        'reg': 5,
        'reg4': 6,
    }
    operand_mnts_slv_iowr_act_din_val = {
        'bs': 1,
        'm0l': 2,
        'm0h': 3,
        's0': 4,
        'pe': 5,
        'm1': 7,
    }
    operand_mnts_pe_row_col_val = {
        'bs': 1,
        'm0l': 2,
        'm0h': 3,
        's0': 4,
        'pe': 5,
        'ac': 6,
        'div': 7,
    }
    operand_mnts_iord_ch0_ch1_val = {
        'm0p0': 1,
        'm0p1': 2,
        'm0p2': 3,
        'm1': 7,
    }
    operand_mnts_bs_cos_rd_val = {
        'on': 1,
    }
    operand_mnts_mem_rd0_rd1_wr_lut_val = {
        'on': 1,
    }
    operand_mnts_params = [
        # parameters in op without '='
        {},
        # parameters in op with '='
        {
            'sel': {'bit': 21, 'val': operand_mnts_module_val},
            # mas0, mas1拢卢 mas1 module only support p0
            'p0': {'bit': 0, 'val': operand_mnts_mst_p0_p1_p2_val},
            'p1': {'bit': 3, 'val': operand_mnts_mst_p0_p1_p2_val},
            'p2': {'bit': 6, 'val': operand_mnts_mst_p0_p1_p2_val},

            # slv, iowr, act
            'din': {'bit': 0, 'val': operand_mnts_slv_iowr_act_din_val},
            # pe
            'row': {'bit': 0, 'val': operand_mnts_pe_row_col_val},
            'col': {'bit': 3, 'val': operand_mnts_pe_row_col_val},
            # iord
            'ch0': {'bit': 0, 'val': operand_mnts_iord_ch0_ch1_val},
            'ch1': {'bit': 3, 'val': operand_mnts_iord_ch0_ch1_val},
            # bs, cos
            'rd': {'bit': 0, 'val': operand_mnts_bs_cos_rd_val},
            # mem
            'rd0': {'bit': 0, 'val': operand_mnts_mem_rd0_rd1_wr_lut_val},
            'rd1': {'bit': 1, 'val': operand_mnts_mem_rd0_rd1_wr_lut_val},
            'wr': {'bit': 2, 'val': operand_mnts_mem_rd0_rd1_wr_lut_val},
            'lut': {'bit': 3, 'val': operand_mnts_mem_rd0_rd1_wr_lut_val},
        }
    ]

    operand_ares_mode = {
        'master0': 0,
        'busrd': 1,
        'master1': 2,
    }

    operand_ares_MasterSelect_BusrdCfg = [
        # bit[12,13] for Master0, bit[21] for busrd
        {"bit": 12, 'val': {
                'select0': 0,
                'select1': 1,
                'select2': 2,
                'select3': 3, }
         },
        {'bit': 21, 'val': {
                'cfg0': 0,
                'cfg1': 1, }
         }
    ]

    # In ares instruction parser, the filed may have
    # Bits assignment re
    operand_ares_bits_assignment = r"([a-z|A-Z]+)\[([01]+)\]"

    ########################## Master0 and selection0
    operand_ares_m0s0_crs = r"sel_row(\d+)"

    ########################## Master0 and selection1
    operand_ares_m0s1_elc = {
        "or": 0,
        "and": 1,
        "xor": 2,
        "nor": 3,
    }
    operand_ares_m0s1_hes = {
        "sel_en": 0,
        "sel_hold": 1,
    }
    operand_ares_m0s1_efos = r"en_from_sour(\d+)"
    operand_ares_m0s1_els = r"sel_en_line(\d+)"

    ########################## Master0 and selection2
    operand_ares_m0s2_aps = {
        "sel_port0": 0,
        "sel_port1": 1,
    }
    operand_ares_m0s2_hlcs = {
        "sel_low8": 0,
        "sel_high8": 1,
    }
    operand_ares_m0s2_mos = r"sel_master_over(\d+)"

    ########################## Master0 and selection3
    operand_ares_m0s3_rcls = r"sel_counter_line(\d+)"
    operand_ares_m0s3_dsc = r"sel_data_sour(\d+)"
    operand_ares_m0s3_dps = r"sel_dp(\d+)"
    operand_ares_m0s3_dcl = r"dcl(\d+)"

    operand_ares_params = [
        # master0 select0
        # ares master, select0, {chs[xxxx], sel_row(x), cmc[xxxx], ces[xxxxxxxx]}
        {
            'chs': {'bit': 16, 'val': 4},
            'crs': {'bit': 14, 'val': operand_ares_m0s0_crs},
            'cmc': {'bit': 4, 'val': 8},
            'ces': {'bit': 0, 'val': 2},
        },

        # master0 select1
        # ares master, select1, {[or|and], [sel_en|sel_hold], en_from_sour(x), sel_en_line(x), elf[xxxx], efcs[xxxxxxxx]}
        {
            'hes': {'bit': 20, 'val': operand_ares_m0s1_hes},
            'elc': {'bit': 18, 'val': operand_ares_m0s1_elc},
            'efos': {'bit': 16, 'val': operand_ares_m0s1_efos},
            'els': {'bit': 14, 'val': operand_ares_m0s1_els},
            'elf': {'bit': 8, 'val': 4},
            'efcs': {'bit': 0, 'val': 8},
        },

        # master0 select2
        # ares master, select2, {[sel_port0 | sel_port1], [sel_low8 | sel_high8], mos[xxxx], eac[xxxx], cas[xxxxxxxx]}
        # ares master, select2, {[sel_port0 | sel_port1], [sel_low8 | sel_high8], sel_master_over(x), eac[xxxx], cas[xxxxxxxx]}
        {
            'aps': {'bit': 19, 'val': operand_ares_m0s2_aps},
            'hlcs': {'bit': 18, 'val': operand_ares_m0s2_hlcs},
            'mos': {'bit': 14, 'val': operand_ares_m0s2_mos},
            'eac': {'bit': 8, 'val': 4},
            'cas': {'bit': 0, 'val': 8},
        },

        # master0 select3
        # ares master, select3, {rcils[xxxx], sel_counter_line(x), sel_data_sour(x), sel_dp(x), dcl(x)}
        {
            'rcils': {'bit': 16, 'val': 4},
            'rcls': {'bit': 14, 'val': operand_ares_m0s3_rcls},
            'dsc': {'bit': 8, 'val': operand_ares_m0s3_dsc},
            'dps': {'bit': 7, 'val': operand_ares_m0s3_dps},
            'dcl': {'bit': 0, 'val': operand_ares_m0s3_dcl},
        }
    ]

    operand_ares_busrd_cfg = [
        # parameters in op with '='
        # busrd cfg=0
        {
            'plane': {'bit': 10, 'bit_len': 2},
            'extend': {'bit': 7, 'bit_len': 3},
            'act': {'bit': 5, 'bit_len': 2},
            'idle': {'bit': 4, 'bit_len': 1},
            'refresh': {'bit': 3, 'bit_len': 1},
            'reset': {'bit': 2, 'bit_len': 1},
            'mode': {'bit': 1, 'bit_len': 1},
            'en': {'bit': 0, 'bit_len': 1}
        },
        # busrd cfg=1
        {
            'ahb_param': {'bit': 0, 'bit_len': 19},
        },
    ]

    operand_ares_master1 = [
        # parameters in op with '='
        # master1
        {
            'lut': {'bit': 18, 'bit_len': 1, 'sign': 'unsigned'},
            'reverse': {'bit': 16, 'bit_len': 2, 'sign': 'unsigned'},
            'io': {'bit': 14, 'bit_len': 1, 'sign': 'unsigned'},
            'idle': {'bit': 11, 'bit_len': 3, 'sign': 'unsigned'},
            'extend': {'bit': 8, 'bit_len': 3, 'sign': 'unsigned'},
            'step': {'bit': 0, 'bit_len': 8, 'sign': 'signed'},
        },
    ]

    operand_mntx_vals = {
        'iord0': 1,
        'iord1': 2,
        'iowr': 3,
        'io': 0,
        'lut': 1,

    }

    operand_mntx_params = [
        # parameters in op without '='
        {
            'slv': {'bit': 21, 'val': 0b00000},
            'pe': {'bit': 21, 'val': 0b00001},
            'sync': {'bit': 21, 'val': 0b01000},
            'master': {'bit': 21, 'val': 0b10000},
            'lmgrp': {'bit': 21, 'val': 0b10001},
            'iolut': {'bit': 21, 'val': 0b10010},
            'port': {'bit': 21, 'val': 0b10011},
            'mode': {'bit': 21, 'val': 0b11000},
        },
        # parameters in op with '='
        {
            'tanh': {'bit': 18, 'val': operand_mntx_vals},
            'sigm': {'bit': 15, 'val': operand_mntx_vals},
            'iowr': {'bit': 12, 'val': operand_mntx_vals},
            'slv1': {'bit': 9, 'val': operand_mntx_vals},
            'slv0': {'bit': 6, 'val': operand_mntx_vals},
            'mas1': {'bit': 3, 'val': operand_mntx_vals},
            'mas0': {'bit': 0, 'val': operand_mntx_vals},
            'pe': {'bit': 12, 'val': operand_mntx_vals},

            'overcheck': {'bit': 20, 'val': operand_mntx_vals},
            'col': {'bit': 4, 'val': operand_mntx_vals},
            'row': {'bit': 0, 'val': operand_mntx_vals},

            'msel': {'bit': 19, 'val': operand_mntx_vals},
            'sel': {'bit': 18, 'val': operand_mntx_vals},
            'iodat': {'bit': 16, 'val': operand_mntx_vals},
            'lmdat3': {'bit': 12, 'val': operand_mntx_vals},
            'lmdat2': {'bit': 8, 'val': operand_mntx_vals},
            'lmdat1': {'bit': 4, 'val': operand_mntx_vals},
            'lmdat0': {'bit': 0, 'val': operand_mntx_vals},

            'grp135w': {'bit': 14, 'val': operand_mntx_vals},
            'grp135r': {'bit': 9, 'val': operand_mntx_vals},
            'grp024w': {'bit': 5, 'val': operand_mntx_vals},
            'grp024r': {'bit': 0, 'val': operand_mntx_vals},

            'ord1': {'bit': 13, 'val': operand_mntx_vals},
            'ord0': {'bit': 9, 'val': operand_mntx_vals},
            'iahb': {'bit': 6, 'val': operand_mntx_vals},
            'ird1': {'bit': 3, 'val': operand_mntx_vals},
            'ird0': {'bit': 0, 'val': operand_mntx_vals},

            'wr': {'bit': 6, 'val': operand_mntx_vals},
            'rd1': {'bit': 3, 'val': operand_mntx_vals},
            'rd0': {'bit': 0, 'val': operand_mntx_vals},

            'm1p1': {'bit': 15, 'val': operand_mntx_vals},
            'm1p0': {'bit': 12, 'val': operand_mntx_vals},
            'm0p1': {'bit': 3, 'val': operand_mntx_vals},
            'm0p0': {'bit': 0, 'val': operand_mntx_vals},
        }
    ]

    operand_dstm0_vals = {
        # slave
        'normal': 0b00,  # bit[9:8]
        'copy': 0b01,
        'rotate': 0b10,
        'fft': 0b11,
    }
    operand_dstm0_outband_vals = {
        '64bit': 0b00,  # bit[7:6]
        '128bit': 0b01,
        '256bit': 0b10,
        '512bit': 0b11,
    }
    operand_dstm0_inband_vals = {
        '1024bit': 0b00,  # bit[5:4]
        '128bit': 0b01,
        '256bit': 0b10,
        '512bit': 0b11,
    }

    operand_dstm0_params = [
        # parameters in op without '='
        {
            # 'master0': {'bit': 24, 'val': 0},
            # 'master1': {'bit': 24, 'val': 1},
            'slave0': {'bit': 24, 'val': 2},
            'slave1': {'bit': 24, 'val': 3},
        },

        # parameters in op with '='
        {
            # slave
            'fftkeep': {'bit': 23, 'val': operand_dstm0_vals},
            'diven': {'bit': 22, 'val': operand_dstm0_vals},
            'exen': {'bit': 21, 'val': operand_dstm0_vals},
            'addrloopen': {'bit': 18, 'val': operand_dstm0_vals},
            'stride': {'bit': 15, 'val': operand_dstm0_vals},
            'max-pool': {'bit': 14, 'val': operand_dstm0_vals},
            'precision': {'bit': 12, 'val': operand_dstm0_vals},
            'blk': {'bit': 10, 'val': operand_dstm0_outband_vals},
            'mode': {'bit': 8, 'val': operand_dstm0_vals},
            'outband': {'bit': 6, 'val': operand_dstm0_outband_vals},
            'inband': {'bit': 4, 'val': operand_dstm0_inband_vals},
            'format': {'bit': 3, 'val': operand_dstm0_vals},
            'reverse_wr': {'bit': 2, 'val': operand_dstm0_vals},
            'sqrten': {'bit': 1, 'val': operand_dstm0_vals},
        }

    ]

    operand_dstm1_vals = {

        's': 0,
        't': 1,
        'r': 2,
        'w': 3,
        'h': 4,
        'c': 5,
        'i': 6,
        'j': 7,
        'k': 1,

    }

    operand_dstm1_params = [
        # parameters in op without '='
        {
            'master0': {'bit': 24, 'val': 0},
            'master1': {'bit': 24, 'val': 1},
            'slave0': {'bit': 24, 'val': 2},
            'slave1': {'bit': 24, 'val': 3},

            'config0': {'bit': 23, 'val': 0},
            'config1': {'bit': 23, 'val': 1},
        },
        # parameters in op with '='
        {
            'source': {'bit': 20, 'val': operand_dstm1_vals},

            'addrm': {'bit': 18, 'val': operand_dstm1_vals},

            'k-enable': {'bit': 17, 'val': operand_dstm1_vals},
            'j-enable': {'bit': 16, 'val': operand_dstm1_vals},
            'i-enable': {'bit': 15, 'val': operand_dstm1_vals},
            'c-enable': {'bit': 14, 'val': operand_dstm1_vals},
            'h-enable': {'bit': 13, 'val': operand_dstm1_vals},
            'w-enable': {'bit': 12, 'val': operand_dstm1_vals},
            'r-enable': {'bit': 11, 'val': operand_dstm1_vals},
            't-enable': {'bit': 10, 'val': operand_dstm1_vals},
            's-enable': {'bit': 9, 'val': operand_dstm1_vals},

            'k-carry': {'bit': 8, 'val': operand_dstm1_vals},
            'j-carry': {'bit': 7, 'val': operand_dstm1_vals},
            'i-carry': {'bit': 6, 'val': operand_dstm1_vals},
            'c-carry': {'bit': 5, 'val': operand_dstm1_vals},
            'h-carry': {'bit': 4, 'val': operand_dstm1_vals},
            'w-carry': {'bit': 3, 'val': operand_dstm1_vals},
            'r-carry': {'bit': 2, 'val': operand_dstm1_vals},
            't-carry': {'bit': 1, 'val': operand_dstm1_vals},
            's-carry': {'bit': 0, 'val': operand_dstm1_vals},
        }

    ]

    operand_dstm2_vals = {

    }

    operand_dstm2_params = [
        # parameters in op without '='
        {
            'master0': {'bit': 24, 'val': 0},
            'master1': {'bit': 24, 'val': 1},
            'slave0': {'bit': 24, 'val': 2},
            'slave1': {'bit': 24, 'val': 3},
        },
        # parameters in op with '='
        {
            'datapath': {'bit': 20, 'val': operand_dstm2_vals},

            'dp-merge': {'bit': 18, 'val': operand_dstm2_vals},

            'k-r-carry': {'bit': 17, 'val': operand_dstm2_vals},
            'j-r-carry': {'bit': 16, 'val': operand_dstm2_vals},
            'i-r-carry': {'bit': 15, 'val': operand_dstm2_vals},
            'c-r-carry': {'bit': 14, 'val': operand_dstm2_vals},
            'h-r-carry': {'bit': 13, 'val': operand_dstm2_vals},
            'w-r-carry': {'bit': 12, 'val': operand_dstm2_vals},
            'r-r-carry': {'bit': 11, 'val': operand_dstm2_vals},
            't-r-carry': {'bit': 10, 'val': operand_dstm2_vals},
            's-r-carry': {'bit': 9, 'val': operand_dstm2_vals},

            'k-l-carry': {'bit': 8, 'val': operand_dstm2_vals},
            'j-l-carry': {'bit': 7, 'val': operand_dstm2_vals},
            'i-l-carry': {'bit': 6, 'val': operand_dstm2_vals},
            'c-l-carry': {'bit': 5, 'val': operand_dstm2_vals},
            'h-l-carry': {'bit': 4, 'val': operand_dstm2_vals},
            'w-l-carry': {'bit': 3, 'val': operand_dstm2_vals},
            'r-l-carry': {'bit': 2, 'val': operand_dstm2_vals},
            't-l-carry': {'bit': 1, 'val': operand_dstm2_vals},
            's-l-carry': {'bit': 0, 'val': operand_dstm2_vals},
        }

    ]

    operand_iowr_vals = {

        '32bit': 0,
        '64bit': 1,
        '128bit': 2,
        '256bit': 3,
        '512bit': 4,
    }

    operand_iowr_params = [
        # parameters in op without '='
        {

        },
        # parameters in op with '='
        {
            'bw': {'bit': 4, 'val': operand_iowr_vals},
            'ch3': {'bit': 3, 'val': operand_iowr_vals},
            'ch2': {'bit': 2, 'val': operand_iowr_vals},
            'ch1': {'bit': 1, 'val': operand_iowr_vals},
            'ch0': {'bit': 0, 'val': operand_iowr_vals},
        }

    ]

    operand_dprc_params = [
        # parameters in op without '='
        {
        },
        # parameters in op with '='
        {
            'signext': {'bit': 21, 'val_max': 1},
            'outlayer': {'bit': 20, 'val_max': 1},
            'comshift': {'bit': 18, 'val_max': 3},
            'intgnet': {'bit': 16, 'val_max': 3},
            'outlayer-mode': {'bit': 4, 'val_max': 3},
            'intgnet-mode': {'bit': 0, 'val_max': 7},
        }

    ]

    operand_rst_vals = {
        'clock': (0b00),
        'reset': (0b01),
    }
    operand_rst_params = [
        # parameters in op without '='
        {
            # reset mode operands
            'master0': {'bit': 0, 'val': 1},
            'master1': {'bit': 1, 'val': 1},
            'slave0': {'bit': 2, 'val': 1},
            'iord': {'bit': 3, 'val': 1},
            'iowr': {'bit': 4, 'val': 1},
            'busrd': {'bit': 5, 'val': 1},
            'pecore': {'bit': 6, 'val': 1},
            'router': {'bit': 7, 'val': 1},
            'ahbins': {'bit': 8, 'val': 1},
            'regtab0': {'bit': 9, 'val': 1},
            'regtab1': {'bit': 10, 'val': 1},
            'regtab2': {'bit': 11, 'val': 1},
            'regtab3': {'bit': 12, 'val': 1},
            'hub': {'bit': 13, 'val': 1},
            'mtq': {'bit': 14, 'val': 1},
        },
        # parameters in op with '='
        {
            'sel': {'bit': 22, 'val': operand_rst_vals},
            # clock mode operands
            'master0': {'bit': 0, 'val': operand_rst_vals},
            'master1': {'bit': 1, 'val': operand_rst_vals},
            'slave0': {'bit': 2, 'val': operand_rst_vals},
            'iord': {'bit': 3, 'val': operand_rst_vals},
            'iowr': {'bit': 4, 'val': operand_rst_vals},
            'busrd': {'bit': 5, 'val': operand_rst_vals},
            'pe': {'bit': 6, 'val': operand_rst_vals},
        }
    ]

    operand_macro_mode_vals = {
        'idle': 0,
        'vec': (1 << 1),
        'fft': (1 << 2),
        'act': (1 << 3),
        'matrix': (1 << 4),
        'cnn': (1 << 4),
    }
    operand_macro_paras = [
        # parameters in op without '='
        {
            'sel': {'bit': 24, 'val': r"^sel([0-1]{1})$", 'radix': 2},
            'para_num': {'bit': 12, 'val': r"para_num\[([0,1]+)\]$", 'radix': 2},
            'upd_sel': {'bit': 11, 'val': r"upd_sel([0,1]{1})$", 'radix': 2},
            'value_0x': {'bit': 0, 'val': r"0x([a-f0-9]{1,8})$", 'radix': 16},
            'value_0b': {'bit': 0, 'val': r"0b([0-1]{1,32})$", 'radix': 2},
        },
        # parameters in op with '='
        {
            'mode': {'bit': 16, 'val': operand_macro_mode_vals},
        },
    ]

    operand_init_vals = {
        'start-master0': (1 << 0),
        'start-slave0': (1 << 1),
        'start-pe': (1 << 2),
        'start-busrd': (1 << 3),
        'start-iowr': (1 << 4),
        'start-iord': (1 << 5),
        'start-master1': (1 << 6),
    }

    operand_smrk_vals = {
        'block': (0 << 4),
        'non-block': (1 << 4),
        'mark0': (1 << 0),
        'mark1': (1 << 1),
        'mark2': (1 << 2),
        'mark3': (1 << 3),
    }

    operand_cmrk_vals = {
        'mark0': (1 << 0),
        'mark1': (1 << 1),
        'mark2': (1 << 2),
        'mark3': (1 << 3),
    }

    operand_seti_mode_paras = {
        "mem_mode": 0,
        "reg_mode": 1,
        "dma_mode": 2,
        "mnt_mode": 3,
    }

    operand_seti_params = [
        # "mem_mode"
        {
            'we': {'bit': 13, 'val': None, 'bit_len': 4},
            'addr': {'bit': 0, 'val': None, 'bit_len': 13},
        },
        # reg_mode
        {
            'cfg': {'bit': 23, 'val': None, 'bit_len': 1},
            'idx': {'bit': 16, 'val': None, 'bit_len': 7},
            'val': {'bit': 0, 'val': None, 'bit_len': 16},
        },
        # dma_mode
        {
            'sel1': {'bit': 3, 'val': None, 'bit_len': 3},
            'sel0': {'bit': 0, 'val': None, 'bit_len': 3},
        },
        # mnt_mode
        {
            'clr': {'bit': 0, 'val': None, 'bit_len': 1},
        }
    ]

    def __init__(self):
        print("extension module - [InstructionExtension] loaded")

    def imm_validate(self, val, bits, signed):
        if bits < 1 or bits > 32:
            raise ValueError('the immediate number has invalid bits')
        if signed != self.IMM_SIGNED and signed != self.IMM_UNSIGNED and signed != self.IMM_BOTH:
            raise ValueError('the immediate number has invalid sign')

        max_val = 0
        min_val = 0
        if signed == self.IMM_SIGNED:
            max_val = ((2 ** (bits - 1)) - 1)
            min_val = (-(2 ** (bits - 1)))
        elif signed == self.IMM_UNSIGNED:
            max_val = ((2 ** bits) - 1)
            min_val = 0
        else:  # can be signed or unsigned depends on the sign bit
            max_val = ((2 ** bits) - 1)
            min_val = (-(2 ** (bits - 1)))

        if val < min_val or val > max_val:
            raise ValueError('the immediate number is out of range [%d : %d]' % (min_val, max_val))

    def ares_started(self, operand):
        operand = operand.replace('\t', ' ').split(',')

        count = 0
        try:
            mode = operand[0].lstrip().rstrip()
            sel = operand[1].lstrip().rstrip()
        except IndexError:
            return -1

        # Mode
        if '=' in mode:
            params = mode.split('=')
            if params[0] != "mode":
                return -1

            if len(params) != 2:
                raise ValueError('invalid op: ' + mode)

            if params[1].isdecimal():
                count += int(params[1]) * 4
            else:
                count += int(self.operand_ares_mode[params[1]]) * 4
        else:
            if mode in self.operand_ares_mode.keys():
                count += int(self.operand_ares_mode[mode]) * 4
            else:
                return -1

        # Select
        if '=' in sel:
            params = sel.split('=')
            if params[0] != "sel":
                return -1

            if len(params) != 2:
                raise ValueError('invalid op: ' + mode)

            if params[1].isdecimal():
                count += int(params[1])
            else:
                count += int(self.operand_ares_select[params[1]])
        else:
            if sel in self.operand_ares_select.keys():
                count += int(self.operand_ares_select[sel])
            else:
                return -1

        return count

    def merge(self, op_code, operand, op_code_next, operand_next):
        if op_code != op_code_next:
            return False
        if ('#' in operand or '#' in operand_next) and (op_code != 'macro'):
            return False

        if op_code not in self.instruction_dict_merge or op_code_next not in self.instruction_dict_merge:
            return False

        bit_dict = {}
        params_dict = {}

        if op_code == 'mnts':
            params_dict = self.operand_mnts_params[0]

        if op_code == 'dstm0':
            params_dict = self.operand_dstm0_params[0]

        if op_code == 'ares':
            count = 0

            # Find the 'ares' start keyword
            count = self.ares_started(operand)
            if count != -1:
                pass
            else:
                raise ValueError("Ares merge error, can't find the start mode and selection")

            next_count = self.ares_started(operand_next)
            if next_count != -1:
                # restart ares
                return False

            return True

        if op_code == 'macro':
            operand_items = operand.replace('\t', ' ').split(',')
            operand_next_items = operand_next.replace('\t', ' ').split(',')

            op_len = len(operand_items)
            op_next_len = len(operand_next_items)

            result_0x = re.search(self.operand_macro_paras[0]['value_0x']['val'], operand_next)
            result_0b = re.search(self.operand_macro_paras[0]['value_0b']['val'], operand_next)

            if '#' in operand_next or op_next_len != 1:
                return False
            if ('#' in operand) and (op_len == 1) and (result_0x or result_0b):
                return True
            if ('#' not in operand) and (op_len > 1) and (result_0x or result_0b):
                return True

        operand = operand.replace('\t', ' ')
        items = operand.split(',')
        for each in items:
            each = (each.lstrip().rstrip())
            each = each.replace('{', '')
            each = each.replace('}', '')

            if each in params_dict:
                if each not in bit_dict:
                    # bit exists
                    if params_dict[each]['bit'] in bit_dict:
                        return False
                    else:
                        bit_dict[each] = params_dict[each]['bit']

        operand_next = operand_next.replace('\t', ' ')
        items_next = operand_next.split(',')
        for each in items_next:
            each = (each.lstrip().rstrip())
            each = each.replace('{', '')
            each = each.replace('}', '')

            if each in params_dict:
                if each not in bit_dict:
                    # bit exists
                    if params_dict[each]['bit'] in bit_dict.values():
                        return False
                    else:
                        bit_dict[each] = params_dict[each]['bit']

        return True

    def parse_op(self, op_code, operand, inst_label_list, index):
        """
        process the op code and operand
        """
        code = 0
        if op_code in self.instruction_dict:
            code = (self.instruction_dict[op_code] << 26)

        if op_code == 'memc':
            code += self.parse_op_memc(operand)
        if op_code == 'mnts':
            code += self.parse_op_mnts(operand)
        if op_code == 'dstm0':
            code += self.parse_op_dstm0(operand)
        if op_code == 'ares':
            code += self.parse_op_ares(operand)
        if op_code == 'iowr':
            code += self.parse_op_iowr(operand)
        if op_code == 'dprc':
            code += self.parse_op_dprc(operand)
        if op_code == 'rst':
            code += self.parse_op_rst(operand)
        if op_code == 'init':
            code += self.parse_op_init(operand)
        if op_code == 'smrk':
            code += self.parse_op_smrk(operand)
        if op_code == 'cmrk':
            code += self.parse_op_cmrk(operand)
        if op_code == 'macro':
            code += self.parse_op_macro(operand)
        if op_code == 'seti':
            code += self.parse_op_seti(operand)

        return code

    def parse_op_memc(self, operand):
        """
        Sample:
        memc  mode=1,access=1,grp0=1,grp1=1,grp2=1,grp3=1
        """
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            imm += (int(operand[0][1:]))
            return imm

        for op in operand:
            params = op.split('=')
            if len(params) == 1:
                imm |= (self.operand_memc_params[0][params[0]]['val'] << self.operand_memc_params[0][params[0]]['bit'])
            if len(params) == 2:
                if params[1].isdecimal():
                    val = int(params[1])
                else:
                    val = self.operand_memc_params[1][params[0]]['val'][params[1]]
                imm |= (val << self.operand_memc_params[1][params[0]]['bit'])
            if len(params) > 2:
                raise ValueError('invalid op: ' + op)

        return imm

    def parse_op_mnts(self, operand):
        """
        Sample:
        mnts sel=mas,p0=bs,p1=reg4,p2=reg
        mnts sel=slv,din=pe
        mnts sel=pe,row=s0,col=ac
        mnts sel=iord,ch0=m0p0,ch1=m0p2
        mnts sel=iowr,din=m0l
        mnts sel=bs,rd=on
        mnts sel=act,din=m0h
        mnts sel=mem,rd0=on,rd1=on,wr=on
        mnts sel=cos,rd=on
        """
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            value = int(operand[0][1:])
            self.imm_validate(value, 26, self.IMM_UNSIGNED)
            imm += value
            return imm

        for op in operand:
            params = op.split('=')
            if len(params) == 1 or len(params) > 2:
                raise ValueError('invalid op: ' + op)
            if len(params) == 2:
                param = params[0]
                param_value = params[1]
                if param not in self.operand_mnts_params[1]:
                    raise ValueError('invalid op: ' + op)
                if param_value.isdecimal() and (int(param_value) in self.operand_mnts_params[1][param]['val'].values()):
                    imm += (int(param_value) << self.operand_mnts_params[1][param]['bit'])
                elif isinstance(param_value, str) and (param_value in self.operand_mnts_params[1][param]['val']):
                    imm += (self.operand_mnts_params[1][param]['val'][param_value] <<
                            self.operand_mnts_params[1][param]['bit'])
                else:
                    raise ValueError('invalid op: ' + op)
        return imm

    def parse_op_ares(self, operand):
        """
        # ares mode=master0,sel=select0 / ares master,select0  are both supported
        # ares mode=busrd /ares busrd; cfg=0/cfg=cfg0/ cfg0 are both valid
        # ahb_param=<data>: data 0x,0b or decimal are all supported

        Syntax:
        ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00100000],ces[10]
        ares mode=master0,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]
        ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]
        ares mode=master0,sel=select3,sel_data_sour1

        ares mode=busrd,cfg=0,act=0/1/2/3,idle=0/1,refresh=0/1,reset=0/1,mode=0/1,en=0/1
        ares mode=busrd,cfg=1,ahb_param=<data>
        """
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            imm += (int(operand[0][1:]))
            self.imm_validate(imm, 26, self.IMM_UNSIGNED)
            return imm

        operand_mode = operand[0]

        # Mode
        ares_mode = 0
        if '=' in operand_mode:
            params = operand_mode.split('=')
            if params[0] != "mode":
                raise ValueError('invalid op: ' + operand_mode)

            if len(params) != 2:
                raise ValueError('invalid op: ' + operand_mode)
            if params[1].isdecimal():
                ares_mode = int(params[1])
                imm += ares_mode << 22
            elif params[1] in self.operand_ares_mode.keys():
                ares_mode = int(self.operand_ares_mode[params[1]])
                imm += (ares_mode << 22)
            else:
                raise ValueError('invalid op: ' + operand_mode)
        else:
            if operand_mode in self.operand_ares_mode.keys():
                ares_mode = int(self.operand_ares_mode[operand_mode])
                imm += ares_mode << 22
            else:
                raise ValueError('invalid op: ' + operand_mode)


        # Select or cfg
        if ares_mode == 0:
            sel_or_cfg = operand[1]
            counter = 0
            if '=' in sel_or_cfg:
                params = sel_or_cfg.split('=')
                if params[0] != 'sel':
                    raise ValueError('invalid op: ' + operand_mode)

                if len(params) != 2:
                    raise ValueError('invalid op: ' + operand_mode)

                if params[1].isdecimal():
                    counter += int(params[1])
                    imm += int(params[1]) << self.operand_ares_MasterSelect_BusrdCfg[0]['bit']
                else:
                    counter += int(self.operand_ares_MasterSelect_BusrdCfg[0]['val'][params[1]])
                    imm += (counter << self.operand_ares_MasterSelect_BusrdCfg[0]['bit'])
            else:
                if sel_or_cfg in self.operand_ares_MasterSelect_BusrdCfg[0]['val'].keys():
                    counter += int(self.operand_ares_MasterSelect_BusrdCfg[0]['val'][sel_or_cfg])
                    imm += counter << self.operand_ares_MasterSelect_BusrdCfg[0]['bit']
                else:
                    raise ValueError('invalid op: ' + sel_or_cfg)

            operand = operand[2:]
            for op in operand:
                if '=' in op:
                    params = op.split('=')
                    if len(params) == 2:
                        if params[1].isdecimal():
                            val = int(params[1])
                        else:
                            val = self.operand_ares_params[counter][params[0]]['val'][params[1]]
                        imm |= (val << self.operand_ares_params[counter][params[0]]['bit'])
                    if len(params) != 2:
                        raise ValueError('invalid op: ' + op)
                else:
                    for i in self.operand_ares_params[counter].items():
                        if isinstance(i[1]['val'], str):
                            val_list = re.findall(i[1]['val'], op)
                            if val_list:
                                imm |= (int(val_list[0]) << i[1]['bit'])
                                break
                            continue
                        elif isinstance(i[1]['val'], dict):
                            if op in i[1]['val'].keys():
                                imm |= int(i[1]['val'][op]) << i[1]['bit']
                                break
                            else:
                                continue
                        elif isinstance(i[1]['val'], int):
                            # find match data -> [type, binary]
                            val_list = re.findall(self.operand_ares_bits_assignment, op)
                            if val_list:
                                val_list = val_list[0]
                                if len(val_list) != 2:
                                    raise ValueError("ares instruction trigger error in" + op)
                                if val_list[0] != i[0]:
                                    continue
                                if len(val_list[1]) != i[1]['val']:
                                    raise ValueError("ares instruction " + op + "length can't match")
                                imm |= int(val_list[1], base=2) << self.operand_ares_params[counter][val_list[0]]['bit']
                                break
                            else:
                                continue
                        else:
                            # Only support assignment statement
                            raise ValueError(op + "parameter unsupport!!!")
                    else:
                        raise ValueError('parameter ' + op + " not support")
        elif ares_mode == 1:
            cfg = 0
            sel_or_cfg = operand[1]
            if '=' in sel_or_cfg:
                params = sel_or_cfg.split('=')
                if params[0] != 'cfg':
                    raise ValueError('invalid op: ' + sel_or_cfg)

                if len(params) != 2:
                    raise ValueError('invalid op: ' + sel_or_cfg)

                if params[1].isdecimal():
                    cfg = int(params[1])
                    if cfg not in [0, 1]:
                        raise ValueError('invalid op: ' + sel_or_cfg)
                    else:
                        imm += cfg << self.operand_ares_MasterSelect_BusrdCfg[1]['bit']
                else:
                    cfg = int(self.operand_ares_MasterSelect_BusrdCfg[1]['val'][params[1]])
                    imm += (cfg << self.operand_ares_MasterSelect_BusrdCfg[1]['bit'])
            else:
                if sel_or_cfg in self.operand_ares_MasterSelect_BusrdCfg[1]['val'].keys():
                    cfg += int(self.operand_ares_MasterSelect_BusrdCfg[1]['val'][sel_or_cfg])
                    imm += cfg << self.operand_ares_MasterSelect_BusrdCfg[1]['bit']
                else:
                    raise ValueError('invalid op: ' + sel_or_cfg)

            operand = operand[2:]
            for op in operand:
                if '=' in op:
                    params = op.split('=')
                    if len(params) == 2 and (params[0] in self.operand_ares_busrd_cfg[cfg].keys()):
                        if params[1].isdecimal():
                            val = int(params[1])
                            if val < 0 or val > 2**self.operand_ares_busrd_cfg[cfg][params[0]]['bit_len']-1:
                                raise ValueError('invalid op: ' + op)
                            else:
                                imm += (val << self.operand_ares_busrd_cfg[cfg][params[0]]['bit'])
                        elif params[1].startswith('0x'):
                            val = int(params[1], 16)
                            if val < 0 or val > 2**self.operand_ares_busrd_cfg[cfg][params[0]]['bit_len']-1:
                                raise ValueError('invalid op: ' + op)
                            else:
                                imm += (val << self.operand_ares_busrd_cfg[cfg][params[0]]['bit'])
                        elif params[1].startswith('0b'):
                            val = int(params[1], 2)
                            if val < 0 or val > 2**self.operand_ares_busrd_cfg[cfg][params[0]]['bit_len']-1:
                                raise ValueError('invalid op: ' + op)
                            else:
                                imm += (val << self.operand_ares_busrd_cfg[cfg][params[0]]['bit'])
                        else:
                            raise ValueError('invalid op: ' + op)
                    else:
                        raise ValueError('invalid op: ' + op)
                else:
                    raise ValueError('invalid op: ' + op)
        elif ares_mode == 2:
            operand = operand[1:]
            for op in operand:
                if '=' in op:
                    params = op.split('=')
                    if len(params) == 2 and (params[0] in self.operand_ares_master1[0].keys()):
                        if self.operand_ares_master1[0][params[0]]['sign'] == 'unsigned':
                            if params[1].isdecimal():
                                val = int(params[1])
                                if val < 0 or val > 2 ** self.operand_ares_master1[0][params[0]]['bit_len'] - 1:
                                    raise ValueError('invalid op: ' + op)
                                else:
                                    imm += (val << self.operand_ares_master1[0][params[0]]['bit'])
                            elif params[1].startswith('0x'):
                                val = int(params[1], 16)
                                if val < 0 or val > 2 ** self.operand_ares_master1[0][params[0]]['bit_len'] - 1:
                                    raise ValueError('invalid op: ' + op)
                                else:
                                    imm += (val << self.operand_ares_master1[0][params[0]]['bit'])
                            elif params[1].startswith('0b'):
                                val = int(params[1], 2)
                                if val < 0 or val > 2 ** self.operand_ares_master1[0][params[0]]['bit_len'] - 1:
                                    raise ValueError('invalid op: ' + op)
                                else:
                                    imm += (val << self.operand_ares_master1[0][params[0]]['bit'])
                            else:
                                raise ValueError('invalid op: ' + op)
                        elif self.operand_ares_master1[0][params[0]]['sign'] == 'signed':
                            if params[1].lstrip('+-').isdecimal():  # 寐ヂ趁铰柯路碌寐访宦好:
                                val = int(params[1])
                                bit_length = self.operand_ares_master1[0][params[0]]['bit_len']
                                if params[1].startswith('-'):
                                    tmp_decimal = (1 << bit_length) + val
                                else:
                                    tmp_decimal = val
                                imm += (tmp_decimal << self.operand_ares_master1[0][params[0]]['bit'])
                            elif params[1].startswith('0x'):
                                val = int(params[1], 16)
                                if self.imm_validate(val, self.operand_ares_master1[0][params[0]]['bit_len'], self.IMM_SIGNED):
                                    imm += (val << self.operand_ares_master1[0][params[0]]['bit'])
                            elif params[1].startswith('0b'):
                                val = int(params[1], 2)
                                if self.imm_validate(val, self.operand_ares_master1[0][params[0]]['bit_len'],
                                                     self.IMM_SIGNED):
                                    imm += (val << self.operand_ares_master1[0][params[0]]['bit'])
                            else:
                                raise ValueError('invalid op: ' + op)
                    else:
                        raise ValueError('invalid op: ' + op)
                else:
                    raise ValueError('invalid op: ' + op)

        return imm

    def parse_op_mntx(self, operand):
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            imm += (int(operand[0][1:]))
            return imm

        for op in operand:
            params = op.split('=')
            if len(params) == 1:
                imm |= (self.operand_mntx_params[0][params[0]]['val'] << self.operand_mntx_params[0][params[0]]['bit'])
            if len(params) == 2:
                if params[1].isdecimal():
                    val = int(params[1])
                else:
                    val = self.operand_mntx_params[1][params[0]]['val'][params[1]]
                imm |= (val << self.operand_mntx_params[1][params[0]]['bit'])
            if len(params) > 2:
                raise ValueError('invalid op: ' + op)

        return imm

    def parse_op_dstm0(self, operand):
        """
        dstm0 slave0,inband=64bit,outband=256bit,precision=1,blk=1
        dstm0 slave0,mode=rotate,format=1
        dstm0 slave0,mode=rotate,format=0,reverse_wr=1
        dstm0 slave0,mode=normal
        dstm0 slave0,fftkeep=1
        dstm0 slave0,stride=2,max-pool=1
        dstm0 slave0,diven=1
        dstm0 slave0,addrloopen=1
        dstm0 slave0,exen=1
        """
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            imm += (int(operand[0][1:]))
            return imm

        for op in operand:
            params = op.split('=')
            if len(params) == 1:
                imm |= (self.operand_dstm0_params[0][params[0]]['val'] << self.operand_dstm0_params[0][params[0]][
                    'bit'])
            if len(params) == 2:
                if params[1].isdecimal():
                    val = int(params[1])
                else:
                    val = self.operand_dstm0_params[1][params[0]]['val'][params[1]]
                imm |= (val << self.operand_dstm0_params[1][params[0]]['bit'])
            if len(params) > 2:
                raise ValueError('invalid op: ' + op)

        return imm

    def parse_op_dstm1(self, operand):
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            imm += (int(operand[0][1:]))
            return imm

        for op in operand:
            params = op.split('=')
            if len(params) == 1:
                imm |= (self.operand_dstm1_params[0][params[0]]['val'] << self.operand_dstm1_params[0][params[0]]
                ['bit'])
            if len(params) == 2:
                if params[1].isdecimal():
                    val = int(params[1])
                else:
                    val = self.operand_dstm1_params[1][params[0]]['val'][params[1]]
                imm |= (val << self.operand_dstm1_params[1][params[0]]['bit'])
            if len(params) > 2:
                raise ValueError('invalid op: ' + op)

        return imm

    def parse_op_dstm2(self, operand):
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            imm += (int(operand[0][1:]))
            return imm

        for op in operand:
            params = op.split('=')
            if len(params) == 1:
                imm |= (self.operand_dstm2_params[0][params[0]]['val'] << self.operand_dstm2_params[0][params[0]]
                ['bit'])
            if len(params) == 2:
                if params[1].isdecimal():
                    val = int(params[1])
                else:
                    val = self.operand_dstm2_params[1][params[0]]['val'][params[1]]
                imm |= (val << self.operand_dstm2_params[1][params[0]]['bit'])
            if len(params) > 2:
                raise ValueError('invalid op: ' + op)

        return imm

    def parse_op_iowr(self, operand):
        """
        Sample:
         iowr bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1
        """
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            imm += (int(operand[0][1:]))
            return imm

        for op in operand:
            params = op.split('=')
            if len(params) == 1:
                imm |= (self.operand_iowr_params[0][params[0]]['val'] << self.operand_iowr_params[0][params[0]]['bit'])
            if len(params) == 2:
                if params[1].isdecimal():
                    val = int(params[1])
                else:
                    val = self.operand_iowr_params[1][params[0]]['val'][params[1]]
                imm |= (val << self.operand_iowr_params[1][params[0]]['bit'])
            if len(params) > 2:
                raise ValueError('invalid op: ' + op)

        return imm

    def parse_op_dprc(self, operand):
        """
        Sample:
        dprc signext=1,outlayer=1,comshift=1,intgnet=2,outlayer-mode=3,intgnet-mode=3
        """
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            val = int(operand[0][1:])
            self.imm_validate(val, 22, self.IMM_UNSIGNED)
            imm += val
            return imm

        for op in operand:
            params = op.split('=')
            if len(params) == 1:
                raise ValueError('invalid op: ' + op)
            if len(params) == 2:
                if params[1].isdecimal():
                    val = int(params[1])
                    if val > self.operand_dprc_params[1][params[0]]['val_max']:
                        raise ValueError('invalid op: ' + op)
                    else:
                        imm += (val << self.operand_dprc_params[1][params[0]]['bit'])
                else:
                    raise ValueError('invalid op: ' + op)
            if len(params) > 2:
                raise ValueError('invalid op: ' + op)

        return imm

    def parse_op_rst(self, operand):
        """
        Sample:
        rst sel=reset,master0,slave0,iord,iowr,busrd,pecore,regtab1,regtab2,regtab3,ahbins,router
        rst sel=clock,master0=1,slave0=0,pe=1,iowr=1,iord=0,busrd=1
        """
        if len(operand) < 1:
            raise ValueError('instruction operand length error')

        imm = 0
        if '#' in operand[0]:
            val = int(operand[0][1:])
            self.imm_validate(val, 24, self.IMM_UNSIGNED)
            imm += val
            return imm

        for op in operand:
            params = op.split('=')
            if len(params) == 1:
                imm |= (self.operand_rst_params[0][params[0]]['val'] << self.operand_rst_params[0][params[0]][
                    'bit'])  # reset mode
            if len(params) == 2:
                if params[1].isdecimal():  # clock mode
                    val = int(params[1])
                    if val not in [0, 1]:
                        raise ValueError('invalid op: ' + op)
                else:
                    val = self.operand_rst_params[1][params[0]]['val'][params[1]]  # operand sel=xxx
                imm |= (val << self.operand_rst_params[1][params[0]]['bit'])
            if len(params) > 2:
                raise ValueError('invalid op: ' + op)

        return imm

    def parse_op_init(self, operand):
        """
        Sample:
        init start-master0,start-slave0,start-pe,start-busrd,start-iowr,start-iord
        """
        if len(operand) < 1:
            raise ValueError('instruction operand length error')

        imm = 0
        if '#' in operand[0]:
            value = int(operand[0][1:])
            if value < 0 or value > 64:
                raise ValueError(f'invalid op: {value}')
            else:
                imm += value
        else:
            for op in operand:
                params = op.split('=')
                if len(params) > 1:
                    raise ValueError('invalid op: ' + op)
                elif len(params) == 1:
                    imm += self.operand_init_vals[params[0]]

        return imm

    def parse_op_smrk(self, operand):
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            imm += (int(operand[0][1:]))
            return imm
        for op in operand:
            params = op.split('=')
            if len(params) == 1:
                imm |= (self.operand_smrk_vals[params[0]])
            if len(params) > 1:
                raise ValueError('invalid op: ' + op)

        return imm

    def parse_op_cmrk(self, operand):
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            imm += (int(operand[0][1:]))
            return imm
        for op in operand:
            params = op.split('=')
            if len(params) == 1:
                imm |= (self.operand_cmrk_vals[params[0]])
            if len(params) > 1:
                raise ValueError('invalid op: ' + op)

        return imm

    def parse_op_macro(self, operand):
        """
        sample: macro mode=<matrix/idle/vec/fft/act/cnn>, sel0, para_num[00000111],upd_sel0,
                macro 0xcccccc
        description: param 'mode' and 'para_num' are mandatory
        """
        if len(operand) < 1:
            raise ValueError('instruction operand length error')

        imm = 0
        if '#' in operand[0]:
            value = int(operand[0][1:])
            self.imm_validate(value, 25, self.IMM_UNSIGNED)  # bit25 is not used
            if value % (2 ** 11) != 0:
                raise ValueError(f'invalid operand for op_code macro: {value}')
            if (value >> 12) % 16 != len(operand[1:]):
                raise ValueError(f'instruction operand length error for op_code macro: {value}')

            imm += value
            for each in operand[1:]:
                if each.startswith('0x'):
                    op = int(each[2:], 16)
                    self.imm_validate(op, 32, self.IMM_UNSIGNED)
                    imm += op
                if each.startswith('0b'):
                    op = int(each[2:], 2)
                    self.imm_validate(op, 32, self.IMM_UNSIGNED)
                    imm += op
            return imm
        else:
            if any('mode=' in str(op) for op in operand) and any('para_num' in str(op) for op in operand):
                mode = operand[0]
                operand = operand[1:]
                expect_para_numbers = 0
                actual_para_numbers = 0
                if '=' in mode:
                    params = mode.split('=')
                    if len(params) != 2 or params[0] != 'mode':
                        raise ValueError(f'invalid operand for op_code macro: {mode}')
                    else:
                        imm += self.operand_macro_paras[1]['mode']['val'][params[1]] << self.operand_macro_paras[1][params[0]]['bit']
                for op in operand:
                    count = 0
                    for key, value in self.operand_macro_paras[0].items():
                        count += 1
                        if re.search(value['val'], op):
                            imm += int(re.search(value['val'], op).group(1), value['radix']) << value['bit']
                            if key == 'para_num':
                                expect_para_numbers = int(re.search(value['val'], op).group(1), value['radix'])
                            if key == 'value_0x' or key == 'value_0b':
                                actual_para_numbers += 1
                            break
                        else:
                            if count == len(self.operand_macro_paras[0]):
                                raise ValueError(f'invalid operand for op_code macro: {op}')
                if expect_para_numbers != actual_para_numbers:
                    raise ValueError(f'instruction operand length error for op_code macro: {actual_para_numbers}')
                return imm
            else:
                raise ValueError("instruction operand err, param 'mode' and 'para_num' are mandatory.")

    def parse_op_seti(self, operand):
        """
        Sample:
        seti mem_mode,we=xxx,addr=xxx
        seti reg_mode,cfg=x,idx=xxx,val=xxxx
        seti dma_mode,sel0=xxx,sel1=xxx
        seti mnt_mode,clr=x
        """
        imm = 0
        mode = operand[0]
        left_operand = operand[1:]

        if '=' in mode:
            params = mode.split('=')
            if params[0] != "mode":
                raise ValueError('invalid op: ' + mode)

            if len(params) != 2:
                raise ValueError('invalid op: ' + mode)

            if params[1].isdecimal():
                if int(params[1]) == 0:
                    counter = 0
                elif int(params[1]) == 1:
                    counter = 1
                    imm |= (1 << 24)
                elif int(params[1]) == 2:
                    counter = 2
                    imm |= (2 << 24)
                elif int(params[1]) == 3:
                    counter = 3
                    imm |= (3 << 24)
                else:
                    raise ValueError('invalid op: ' + mode)
            else:
                raise ValueError('invalid op: ' + mode)
        else:
            if mode in self.operand_seti_mode_paras.keys():
                counter = int(self.operand_seti_mode_paras[mode])
                imm += (int(self.operand_seti_mode_paras[mode]) << 24)
            else:
                raise ValueError('invalid op: ' + mode)

        if len(left_operand) > 0 and counter in [0, 1, 2, 3]:
            for op in left_operand:
                if '=' in op:
                    params = op.split('=')
                    if len(params) == 2:
                        if params[0] in self.operand_seti_params[counter].keys():
                            if params[1].startswith('0x'):
                                value = int(params[1], 16)
                            elif params[1].startswith('0b'):
                                value = int(params[1], 2)
                            elif params[1].isdecimal():
                                value = int(params[1])
                            else:
                                raise ValueError(f'invalid op: {op}')

                            if value < 0 or value > (2 ** self.operand_seti_params[counter][params[0]]['bit_len']-1):
                                raise ValueError(f'invalid op: {op}')
                            else:
                                imm += value << self.operand_seti_params[counter][params[0]]['bit']
                        else:
                            raise ValueError(f'invalid op: {op}')
                    else:
                        raise ValueError(f'invalid op: {op}')
                else:
                    raise ValueError(f'invalid op: {op}')
        else:
            raise ValueError(f'invalid op: {operand}')

        return imm


class InstFuncLabel:
    def __init__(self):
        self.size = 0
        self.list_inst = []
        self.list_label = []

    def find_label_pos(self, label):
        return self.list_label.index(label)

    def add(self, inst, label):
        self.list_inst.append(inst)
        self.list_label.append(label)
        self.size += 1

    def length(self):
        return self.size


class InstructionParser(object):
    instruction_dict = {
        'jump': 0b000001,
        'repeat': 0b001000,
        'wait': 0b100000,
        'cmp': 0b000010,
        'cmps': 0b000010,
        'b': 0b000011,
        'bl': 0b000011,
        'bx': 0b000011,
        'beq': 0b000011,
        'blt': 0b000011,
        'bgt': 0b000011,
        'bne': 0b000011,
        'ble': 0b000011,
        'bge': 0b000011,
        'ldro': 0b000100,
        'lea': 0b000101,
        'ldr': 0b001010,
        'ldrb': 0b001010,
        'ldrh': 0b001010,
        'ldrsb': 0b001010,
        'ldrsh': 0b001010,
        'ldm': 0b001010,
        'pop': 0b001010,
        'stro': 0b000110,
        'str': 0b001011,
        'strb': 0b001011,
        'strh': 0b001011,
        'strsb': 0b001011,
        'strsh': 0b001011,
        'stm': 0b001011,
        'push': 0b001011,
        'setr': 0b010000,
        'setrh': 0b010000,
        'setrl': 0b010000,
        'setih': 0b010111,
        'setil': 0b010111,
        'gopr': 0b010001,
        'addl': 0b010001,
        'addm': 0b010001,
        'add': 0b010001,
        'subl': 0b010001,
        'subm': 0b010001,
        'sub': 0b010001,
        'andl': 0b010010,
        'andm': 0b010010,
        'and': 0b010010,
        'notl': 0b010010,
        'notm': 0b010010,
        'not': 0b010010,
        'orrl': 0b010011,
        'orrm': 0b010011,
        'orr': 0b010011,
        'xorl': 0b010011,
        'xorm': 0b010011,
        'xor': 0b010011,
        'asr': 0b010100,
        'lsr': 0b010100,
        'lsl': 0b010101,
        'mul': 0b010110,
        'muls': 0b010110,
        'mulsb': 0b010110,
        'mulb': 0b010110,
        'mulshl': 0b010110,
        'mulhl': 0b010110,
        'mulshm': 0b010110,
        'mulhm': 0b010110,
        'mov': 0b011000,
        'movb': 0b011000,
        'movh': 0b011000,
        'movl': 0b011000,
        'cmov': 0b011001,
        'cmoveq': 0b011001,
        'cmovgt': 0b011001,
        'cmovlt': 0b011001,
        'cmovne': 0b011001,
        'cmovle': 0b011001,
        'cmovge': 0b011001,
    }

    instruction_dict_split = {
        # instructions below need to split
        'setr': {'opcode': 0b010000,
                 'split': {
                     'setrh': 0b010000,
                     'setrl': 0b010000,}
                 }
    }

    operand_wait = {
        'non-block': 1 << 25,
        'block': 0 << 25,
        'interrupt': 1 << 24,
        'event': 1 << 23,
        'status': 1 << 22,
        'id': 1 << 12,
        'dma1': 1 << 8,
        'dma0': 1 << 7,
        'busrd': 1 << 6,
        'iowr': 1 << 5,
        'master0': 1 << 4,
        'master1': 1 << 3,
        'slave0': 1 << 2,
        'slave1': 1 << 1,
        'pe': 1 << 0,
    }

    inst_extension = None

    IMM_BOTH = 2
    IMM_SIGNED = 1
    IMM_UNSIGNED = 0

    def __init__(self, extension=False):
        if extension == True:
            self.inst_extension = InstructionExtension()

    def imm_validate(self, val, bits, signed):
        if bits < 1 or bits > 32:
            raise ValueError('the immediate number has invalid bits')
        if signed != self.IMM_SIGNED and signed != self.IMM_UNSIGNED and signed != self.IMM_BOTH:
            raise ValueError('the immediate number has invalid sign')

        max_val = 0
        min_val = 0
        if signed == self.IMM_SIGNED:
            max_val = ((2 ** (bits - 1)) - 1)
            min_val = (-(2 ** (bits - 1)))
        elif signed == self.IMM_UNSIGNED:
            max_val = ((2 ** bits) - 1)
            min_val = 0
        else:  # can be signed or unsigned depends on the sign bit
            max_val = ((2 ** bits) - 1)
            min_val = (-(2 ** (bits - 1)))

        if val < min_val or val > max_val:
            raise ValueError('the immediate number is out of range [%d : %d]' % (min_val, max_val))

    def parse_op_jump(self, operand):
        if len(operand) != 1:
            raise ValueError('instruction operand length not equal to 1')

        dst = operand[0]
        self.imm_validate(int(dst[1:]), 24, self.IMM_SIGNED)

        imm = 0

        if '-' in dst:
            imm += (0x1000000 - int(dst[2:]))
        else:
            imm += int(dst[1:])

        return imm

    def parse_op_repeat(self, operand):
        if len(operand) != 3:
            raise ValueError('instruction operand length not equal to 3')

        loop_id = operand[0]
        self.imm_validate(int(loop_id[1:]), 1, self.IMM_UNSIGNED)
        loop_num = operand[1]
        self.imm_validate(int(loop_num[1:]), 16, self.IMM_UNSIGNED)
        offset = operand[2]
        self.imm_validate(int(offset[1:]), 5, self.IMM_UNSIGNED)

        imm = 0
        imm += (int(loop_id[1:]) << 24)
        imm += (int(loop_num[1:]) << 8)
        imm += (int(offset[1:]))

        return imm

    def parse_op_wait(self, operand):
        if len(operand) < 1:
            raise ValueError('instruction operand length error')
        imm = 0
        if '#' in operand[0]:
            self.imm_validate(int(operand[0][1:]), 26, self.IMM_UNSIGNED)
            imm += (int(operand[0][1:]))
            return imm

        for each in operand:
            if each not in self.operand_wait:
                if re.match('id([0-3]?[0-9]?)', each) != None:
                    imm += (int(each[2:]) << 12)
                else:
                    print('********************************')
                    print('unrecognized operand: ' + each + '\n')
                    print('supported operands for WAIT: ')
                    print(self.operand_wait.keys())
                    print('********************************\n')
                    raise ValueError('operand unrecognized')
            else:
                imm += (self.operand_wait[each])

        return imm

    def parse_op_cmp(self, operand):
        if len(operand) != 2:
            raise ValueError('instruction operand length not equal to 2')

        dst = operand[0]
        src = operand[1]

        # no sign extension
        imm = 0b1 << 25
        if '#' in src:
            self.imm_validate(int(src[1:]), 16, self.IMM_UNSIGNED)
            imm += (1 << 24)
            if '-' in src:
                raise ValueError("instruction 'cmp' not support sign operate, usb 'cmps'")
            else:
                imm += int(src[1:])
        else:
            imm += (int(src[1:]) << 8)
        imm += (int(dst[1:]) << 16)

        return imm

    def parse_op_cmps(self, operand):
        if len(operand) != 2:
            raise ValueError('instruction operand length not equal to 2')

        dst = operand[0]
        src = operand[1]

        imm = 0
        if '#' in src:
            self.imm_validate(int(src[1:]), 16, self.IMM_SIGNED)
            imm += (1 << 24)
            if '-' in src:
                imm += (0x10000 - int(src[2:]))
            else:
                imm += int(src[1:])
        else:
            imm += (int(src[1:]) << 8)
        imm += (int(dst[1:]) << 16)

        return imm

    def parse_op_b(self, operand, cond, inst_label_list, index):
        '''
        :param index: instruction b's index in instruction_list after stripping and validating
        :return: imm
        '''
        if len(operand) != 1:
            raise ValueError('instruction operand length not equal to 1')

        dst = operand[0]

        imm = 0

        imm += (cond << 19)

        if dst.startswith('#'):
            self.imm_validate(int(dst[1:]), 16, self.IMM_SIGNED)
            imm += (0b1 << 24)
            if '-' in dst:
                imm += (0x10000 - int(dst[2:]))
            else:
                imm += int(dst[1:])
        elif re.match('r([0-3]?[0-9]?)', dst) != None:
            imm += (int(dst[1:]) << 8)
            imm += (0b1 << 23)  # direct pc mode
        else:  # label needs an offset
            imm += (1 << 24)
            dst_pos = inst_label_list.find_label_pos(dst)
            offset = (dst_pos - index)
            if offset > 32767 or offset < -32768:
                raise ValueError('b instruction has an out range offset: ' + offset)
            if offset < 0:
                offset = 0x10000 + offset
            imm += offset

        return imm

    def parse_op_ldro(self, operand):
        if len(operand) != 3:
            raise ValueError('instruction operand length not equal to 3')

        dst = operand[0]
        src = operand[1]
        imm = operand[2]

        data = 0
        data += (int(dst[1:]) << 21)
        data += (int(src[1:]) << 16)

        if '#' in imm:
            self.imm_validate(int(imm[1:]), 16, self.IMM_SIGNED)
            if '-' in imm:
                data += (0x10000 - int(imm[2:]))
            else:
                data += int(imm[1:])
        else:
            raise ValueError('the immediate data format error')

        return data

    def parse_op_lea(self, operand):
        if len(operand) != 3:
            raise ValueError('instruction operand length not equal to 3')

        dst = operand[0]
        src = operand[1]
        imm = operand[2]

        data = 0
        data += (int(dst[1:]) << 21)
        data += (int(src[1:]) << 16)

        if '#' in imm:
            self.imm_validate(int(imm[1:]), 16, self.IMM_SIGNED)
            if '-' in imm:
                data += (0x10000 - int(imm[2:]))
            else:
                data += int(imm[1:])
        else:
            raise ValueError('the immediate data format error')

        return data

    def parse_op_ldr(self, operand):
        if len(operand) != 2:
            raise ValueError('instruction operand length not equal to 2')

        dst = operand[0]
        src = operand[1]

        imm = 0
        imm += (int(dst[1:]) << 15)
        if '[' in src:
            src = src.replace('[', '')
        if ']' in src:
            src = src.replace(']', '')

        imm += (int(src[1:]) << 8)

        return imm

    def parse_op_ldrb(self, operand):
        return (0b1 << 25) + (0b10 << 21) + self.parse_op_ldr(operand)

    def parse_op_ldrh(self, operand):
        return (0b1 << 25) + (0b01 << 21) + self.parse_op_ldr(operand)

    def parse_op_ldrsb(self, operand):
        return (0b10 << 21) + self.parse_op_ldr(operand)

    def parse_op_ldrsh(self, operand):
        return (0b01 << 21) + self.parse_op_ldr(operand)

    def parse_op_ldm(self, operand):
        reglist = []
        if '-' in operand[1]:
            reglist.append(1)
            regs = operand[1].split('-')
            operand[1] = regs[0]
            rng = int(regs[1][1:]) - int(regs[0][1:])
            if rng > 7 or rng < 0:
                raise ValueError('reglist is invalid')
            for each in range(rng):
                reglist.append(1)
            for each in range(7 - rng):
                reglist.append(0)
        else:
            reglist = [1, 0, 0, 0, 0, 0, 0, 0]
            regs = operand[1:]
            base = int(regs[0][1:])
            for each in regs[1:]:
                if int(each[1:]) - base > 7 or int(each[1:]) - base < 0:
                    raise ValueError('reglist is invalid')
                else:
                    reglist[(int(each[1:]) - base)] = 1
        msk = 0b00000000
        for i in range(8):
            if reglist[i] == 0:
                msk = msk | (0b1 << i)
        operand = [operand[1], operand[0]]
        return (0b01 << 23) + msk + self.parse_op_ldr(operand)

    def parse_op_pop(self, operand):
        if len(operand) != 1:
            raise ValueError('instruction operand length not equal to 1')

        operand.append('[r31]')  # append [sp]
        if '-' in operand[0]:
            operand[0] = operand[0][:operand[0].find('-')]
            return (0b1 << 24) + (0b01 << 23) + self.parse_op_ldr(operand)
        else:
            return (0b1 << 24) + self.parse_op_ldr(operand)

    def parse_op_stro(self, operand):
        return self.parse_op_ldro(operand)

    def parse_op_str(self, operand):
        return self.parse_op_ldr(operand)

    def parse_op_strb(self, operand):
        return self.parse_op_ldrb(operand)

    def parse_op_strh(self, operand):
        return self.parse_op_ldrh(operand)

    def parse_op_strsb(self, operand):
        return self.parse_op_ldrsb(operand)

    def parse_op_strsh(self, operand):
        return self.parse_op_ldrsh(operand)

    def parse_op_stm(self, operand):
        if '-' in operand[1]:
            regs = operand[1].split('-')
            operand[1] = regs[0]
        operand = [operand[1], operand[0]]
        return (0b01 << 23) + self.parse_op_str(operand)

    def parse_op_push(self, operand):
        if len(operand) != 1:
            raise ValueError('instruction operand length not equal to 1')

        operand.append('[r31]')  # append [sp]
        if '-' in operand[0]:
            operand[0] = operand[0][:operand[0].find('-')]
            return (0b1 << 24) + (0b01 << 23) + self.parse_op_str(operand)
        else:
            return (0b1 << 24) + self.parse_op_str(operand)

    def parse_op_setr(self, operand):
        if len(operand) != 2:
            raise ValueError('instruction operands not equal to 2')

        dst = operand[0]
        src = operand[1][1:]

        min_data = -(2**31)
        max_data = 2**32-1
        high_16 = None
        low_16 = None

        if src.startswith('-'):
            if src.strip('-').isdecimal():
                if int(src) < min_data:
                    raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
                else:
                    data = 2**32 + int(src)
                    low_16 = data & 0xFFFF
                    high_16 = data >> 16
            if src.strip('-').startswith('0b'):
                if int(src, 2) < min_data:
                    raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
                else:
                    data = 2 ** 32 + int(src, 2)
                    low_16 = data & 0xFFFF
                    high_16 = data >> 16
            if src.strip('-').startswith('0x'):
                if int(src, 16) < min_data:
                    raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
                else:
                    data = 2 ** 32 + int(src, 16)
                    low_16 = data & 0xFFFF
                    high_16 = data >> 16
        elif src.isdecimal():
            if int(src) > max_data:
                raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
            else:
                low_16 = (int(src) & 0xFFFF)
                high_16 = (int(src) >> 16)
        elif src.startswith('0b'):
            if int(src, 2) > max_data:
                raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
            else:
                low_16 = (int(src, 2) & 0xFFFF)
                high_16 = (int(src, 2) >> 16)
        elif src.startswith('0x'):
            if int(src, 16) > max_data:
                raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
            else:
                low_16 = (int(src, 16) & 0xFFFF)
                high_16 = (int(src, 16) >> 16)
        else:
            raise ValueError(f'the immediate number is invalid')

        high_operand = [dst[:], f'#{high_16}']
        low_operand = [dst[:], f'#{low_16}']

        return [high_operand, low_operand]

    def parse_op_setrh(self, operand):
        print('setrh_operand', operand)
        if len(operand) != 2:
            raise ValueError('instruction operands not equal to 2')

        mod = '#3'  # 0b00011, only apply to 16 MSB, preserve the 16 LSB
        operand.insert(1, mod)

        imm = 0
        dst = operand[0]
        self.imm_validate(int(mod[1:]), 5, self.IMM_UNSIGNED)
        imm += (int(dst[1:]) << 16)
        imm += (int(mod[1:]) << 21)

        src = operand[2][1:]
        min_data = -2**15
        max_data = 2**16-1
        if src.startswith('-'):
            if src.strip('-').isdecimal():
                if int(src) < min_data:
                    raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
                else:
                    imm += 2**16 + int(src)
            if src.strip('-').startswith('0b'):
                if int(src, 2) < min_data:
                    raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
                else:
                    imm += 2 ** 16 + int(src, 2)
            if src.strip('-').startswith('0x'):
                if int(src, 16) < min_data:
                    raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
                else:
                    imm += 2 ** 16 + int(src, 16)
        elif src.isdecimal():
            if int(src) > max_data:
                raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
            else:
                imm += int(src)
        elif src.startswith('0b'):
            if int(src, 2) > max_data:
                raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
            else:
                imm += int(src, 2)
        elif src.startswith('0x'):
            if int(src, 16) > max_data:
                raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
            else:
                imm += int(src, 16)
        else:
            raise ValueError(f'the immediate number is invalid')

        return imm

    def parse_op_setrl(self, operand):
        print('setrl_operand', operand)
        if len(operand) != 2:
            raise ValueError('instruction operands not equal to 2')

        mod = '#12'  # 0b01100, only apply to 16 LSB, preserve the 16 MSB
        operand.insert(1, mod)
        imm = 0
        dst = operand[0]
        self.imm_validate(int(mod[1:]), 5, self.IMM_UNSIGNED)
        imm += (int(dst[1:]) << 16)
        imm += (int(mod[1:]) << 21)

        src = operand[2][1:]
        min_data = -2 ** 15
        max_data = 2 ** 16 - 1
        if src.startswith('-'):
            if src.strip('-').isdecimal():
                if int(src) < min_data:
                    raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
                else:
                    imm += 2 ** 16 + int(src)
            if src.strip('-').startswith('0b'):
                if int(src, 2) < min_data:
                    raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
                else:
                    imm += 2 ** 16 + int(src, 2)
            if src.strip('-').startswith('0x'):
                if int(src, 16) < min_data:
                    raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
                else:
                    imm += 2 ** 16 + int(src, 16)
        elif src.isdecimal():
            if int(src) > max_data:
                raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
            else:
                imm += int(src)
        elif src.startswith('0b'):
            if int(src, 2) > max_data:
                raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
            else:
                imm += int(src, 2)
        elif src.startswith('0x'):
            if int(src, 16) > max_data:
                raise ValueError(f'the immediate number is out of range [{min_data} : {max_data}]')
            else:
                imm += int(src, 16)
        else:
            raise ValueError(f'the immediate number is invalid')

        return imm

    def parse_op_setih(self, operand):  # discard in VenusA
        mod = '#1'  # only apply to 16 MSB, preserve the 16 LSB
        operand.insert(1, mod)
        return self.parse_op_seti(operand)

    def parse_op_setil(self, operand):  # discard in VenusA
        mod = '#0'  # only apply to 16 LSB, preserve the 16 MSB
        operand.insert(1, mod)
        return self.parse_op_seti(operand)

    def parse_op_gopr(self, operand):
        if len(operand) != 3:
            raise ValueError('instruction operands not equal to 3')

        mod = operand[0]
        self.imm_validate(int(mod[1:]), 3, self.IMM_UNSIGNED)
        dst = operand[1]
        src = operand[2]

        imm = 0
        imm += (int(mod[1:]) << 21)
        imm += (int(dst[1:]) << 16)

        if '#' in src:
            self.imm_validate(int(src[1:]), 16, self.IMM_BOTH)
            imm += (0b1 << 24)
            if '-' in src:
                imm += (0x10000 - int(src[2:]))
            else:
                imm += int(src[1:])
            if int(src[1:]) > 0x7FFF:
                imm += (0b1 << 25)
        else:
            imm += (int(src[1:]) << 8)

        return imm

    def parse_op_add(self, operand):
        return self.parse_op_gopr(operand)

    def parse_op_sub(self, operand):
        return self.parse_op_gopr(operand)

    def parse_op_and(self, operand):
        if len(operand) != 2:
            raise ValueError('instruction operands not equal to 2')

        dst = operand[0]
        src = operand[1]

        imm = 0
        imm += (int(dst[1:]) << 16)

        imm += (0b1 << 25)  # bit 25 reserved 1 for AND and ORR

        if '#' in src:
            self.imm_validate(int(src[1:]), 16, self.IMM_UNSIGNED)
            imm += (0b1 << 24)
            imm += int(src[1:])
        else:
            imm += (int(src[1:]) << 8)

        return imm

    def parse_op_not(self, operand):
        if len(operand) != 2:
            raise ValueError('instruction operands not equal to 2')

        dst = operand[0]
        src = operand[1]

        imm = 0
        imm += (int(dst[1:]) << 16)

        if '#' in src:
            self.imm_validate(int(src[1:]), 16, self.IMM_UNSIGNED)
            imm += (0b1 << 24)
            imm += int(src[1:])
        else:
            imm += (int(src[1:]) << 8)

        return imm

    def parse_op_orr(self, operand):
        return self.parse_op_and(operand)

    def parse_op_xor(self, operand):
        return self.parse_op_not(operand)

    def parse_op_lsr(self, operand):
        if len(operand) != 2:
            raise ValueError('instruction operands not equal to 2')

        dst = operand[0]
        src = operand[1]

        imm = 0
        imm += (int(dst[1:]) << 16)

        if '#' in src:
            self.imm_validate(int(src[1:]), 5, self.IMM_UNSIGNED)
            imm += (0b1 << 24)
            imm += int(src[1:])
        else:
            imm += (int(src[1:]) << 8)

        return imm

    def parse_op_asr(self, operand):
        return (0b1 << 25) + self.parse_op_lsr(operand)

    def parse_op_lsl(self, operand):
        return self.parse_op_lsr(operand)

    def parse_op_mul(self, operand):
        if len(operand) != 2:
            raise ValueError('instruction operands not equal to 2')

        dst = operand[0]
        src = operand[1]

        imm = 0
        imm += (int(dst[1:]) << 16)

        imm += (int(src[1:]) << 8)

        return imm

    def parse_op_mov(self, operand):
        if len(operand) != 2:
            raise ValueError('instruction operands not equal to 2')

        dst = operand[0]
        src = operand[1]

        imm = 0
        imm += (int(dst[1:]) << 16)

        if '#' in src:
            self.imm_validate(int(src[1:]), 16, self.IMM_BOTH)
            imm += (0b1 << 24)
            if '-' in src:
                imm += (0x10000 - int(src[2:]))
            else:
                imm += int(src[1:])
            if int(src[1:]) > 0x7FFF:
                imm += (0b1 << 25)
        else:
            imm += (0b1 << 25)
            imm += (int(src[1:]) << 8)

        return imm

    def parse_op_move(self, operand, cond):
        if len(operand) != 2:
            raise ValueError('instruction operands not equal to 2')

        dst = operand[0]
        src = operand[1]

        imm = 0
        imm += (cond << 21)

        imm += (int(dst[1:]) << 16)

        if '#' in src:
            self.imm_validate(int(src[1:]), 16, self.IMM_BOTH)
            imm += (0b1 << 24)
            if '-' in src:
                imm += (0x10000 - int(src[2:]))
            else:
                imm += int(src[1:])
            if int(src[1:]) > 0x7FFF:
                imm += (0b1 << 25)
        else:
            imm += (0b1 << 25)
            imm += (int(src[1:]) << 8)

        return imm

    def parse_op(self, op_code, operand, inst_label_list, index):
        """
        process the op code and operand
        """
        code = 0
        if op_code in self.instruction_dict:
            if op_code == 'setr':
                pass
            else:
                code = (self.instruction_dict[op_code] << 26)  # high 6 bits is op_code

        if op_code == 'jump':
            code += self.parse_op_jump(operand)
        if op_code == 'repeat':
            code += self.parse_op_repeat(operand)
        if op_code == 'wait':
            code += self.parse_op_wait(operand)
        if op_code == 'cmp':
            code += self.parse_op_cmp(operand)
        if op_code == 'cmps':
            code += self.parse_op_cmps(operand)
        if op_code in ['b', 'bl', 'bx', 'beq', 'bgt', 'blt', 'bne', 'ble', 'bge']:
            cond = 0b110
            if op_code == 'bgt':
                cond = 0b000
            if op_code == 'beq':
                cond = 0b010
            if op_code == 'blt':
                cond = 0b100
            if op_code == 'bne':
                cond = 0b011
            if op_code == 'ble':
                cond = 0b001
            if op_code == 'bge':
                cond = 0b101
            if op_code == 'bl':  # branch with LR updated
                code += (0b1 << 22)
            code += self.parse_op_b(operand, cond, inst_label_list, index)
        if op_code == 'ldro':
            code += self.parse_op_ldro(operand)
        if op_code == 'ldr':
            code += self.parse_op_ldr(operand)
        if op_code == 'ldrb':
            code += self.parse_op_ldrb(operand)
        if op_code == 'ldrh':
            code += self.parse_op_ldrh(operand)
        if op_code == 'ldrsb':
            code += self.parse_op_ldrsb(operand)
        if op_code == 'ldrsh':
            code += self.parse_op_ldrsh(operand)
        if op_code == 'ldm':
            code += self.parse_op_ldm(operand)
        if op_code == 'pop':
            code += self.parse_op_pop(operand)
        if op_code == 'lea':
            code += self.parse_op_lea(operand)
        if op_code == 'str':
            code += self.parse_op_str(operand)
        if op_code == 'stro':
            code += self.parse_op_stro(operand)
        if op_code == 'strb':
            code += self.parse_op_strb(operand)
        if op_code == 'strh':
            code += self.parse_op_strh(operand)
        if op_code == 'strsb':
            code += self.parse_op_strsb(operand)
        if op_code == 'stm':
            code += self.parse_op_stm(operand)
        if op_code == 'strsh':
            code += self.parse_op_strsh(operand)
        if op_code == 'push':
            code += self.parse_op_push(operand)
        if op_code == 'setr':
            pass
        if op_code == 'setrh':
            code += self.parse_op_setrh(operand)
        if op_code == 'setrl':
            code += self.parse_op_setrl(operand)
        if op_code == 'setih':
            code += self.parse_op_setih(operand)
        if op_code == 'setil':
            code += self.parse_op_setil(operand)
        if op_code == 'gopr':
            code += self.parse_op_gopr(operand)
        if op_code == 'add' or op_code == 'addm' or op_code == 'addl':
            mod = ''
            if op_code == 'addl':
                mod = '#2'  # 0b010, only apply to 16 LSB
            if op_code == 'addm':
                mod = '#1'  # 0b001, only apply to 16 MSB
            if op_code == 'add':
                mod = '#0'  # 0b000, immediate with signed extended & apply to the word
            operand.insert(0, mod)
            code += self.parse_op_add(operand)
        if op_code == 'sub' or op_code == 'subm' or op_code == 'subl':
            mod = ''
            if op_code == 'subl':
                mod = '#6'  # 0b110, only apply to 16 LSB
            if op_code == 'subm':
                mod = '#5'  # 0b101, only apply to 16 MSB
            if op_code == 'sub':
                mod = '#4'  # 0b100, immediate with signed extended & apply to the word
            operand.insert(0, mod)
            code += self.parse_op_sub(operand)
        if op_code == 'and' or op_code == 'andm' or op_code == 'andl':
            if op_code == 'andl':
                code += (0b10 << 21)  # only apply to 16 LSB
            if op_code == 'andm':
                code += (0b01 << 21)  # only apply to 16 MSB
            if op_code == 'and':
                code += (0b00 << 21)  # immediate with 0 extended & apply to the word
            code += self.parse_op_and(operand)
        if op_code == 'not' or op_code == 'notm' or op_code == 'notl':
            if op_code == 'notl':
                code += (0b10 << 21)  # only apply to 16 LSB
            if op_code == 'notm':
                code += (0b01 << 21)  # only apply to 16 MSB
            if op_code == 'not':
                code += (0b00 << 21)  # immediate with 0 extended & apply to the word
            code += self.parse_op_not(operand)
        if op_code == 'orr' or op_code == 'orrm' or op_code == 'orrl':
            if op_code == 'orrl':
                code += (0b10 << 21)  # only apply to 16 LSB
            if op_code == 'orrm':
                code += (0b01 << 21)  # only apply to 16 MSB
            if op_code == 'orr':
                code += (0b00 << 21)  # immediate with 0 extended & apply to the word
            code += self.parse_op_orr(operand)
        if op_code == 'xor' or op_code == 'xorm' or op_code == 'xorl':
            if op_code == 'xorl':
                code += (0b10 << 21)  # only apply to 16 LSB
            if op_code == 'xorm':
                code += (0b01 << 21)  # only apply to 16 MSB
            if op_code == 'xor':
                code += (0b00 << 21)  # immediate with 0 extended & apply to the word
            code += self.parse_op_xor(operand)
        if op_code == 'lsl':
            code += self.parse_op_lsl(operand)
        if op_code == 'lsr':
            code += self.parse_op_lsr(operand)
        if op_code == 'asr':
            code += self.parse_op_asr(operand)
        if op_code == 'mul' or op_code == 'muls' or op_code == 'mulsb' or op_code == 'mulb' or op_code == 'mulshl' or op_code == 'mulhl' or op_code == 'mulshm' or op_code == 'mulhm':
            if op_code == 'mul':
                code += (0b100 << 21)
            if op_code == 'muls':
                pass
            if op_code == 'mulsb':
                code += (0b010 << 21)
            if op_code == 'mulb':
                code += (0b110 << 21)
            if op_code == 'mulshl':
                code += (0b001 << 21)
            if op_code == 'mulhl':
                code += (0b101 << 21)
            if op_code == 'mulshm':
                code += (0b011 << 21)
            if op_code == 'mulhm':
                code += (0b111 << 21)
            code += self.parse_op_mul(operand)
        if op_code in ['mov', 'movb', 'movh', 'movl']:
            if op_code == 'movb':
                code += (0b10 << 21)  # only apply to 8 LSB
            if op_code == 'movh':
                code += (0b11 << 21)  # only apply to 16 MSB
            if op_code == 'movl':
                code += (0b01 << 21)  # only apply to 16 LSB
            code += self.parse_op_mov(operand)
        if op_code in ['cmov', 'cmoveq', 'cmovgt', 'cmovlt', 'cmovne', 'cmovle', 'cmovge']:
            cond = 0b110
            if op_code == 'cmovgt':
                cond = 0b000
            if op_code == 'cmoveq':
                cond = 0b010
            if op_code == 'cmovlt':
                cond = 0b100
            if op_code == 'cmovne':
                cond = 0b011
            if op_code == 'cmovle':
                cond = 0b001
            if op_code == 'cmovge':
                cond = 0b101
            code += self.parse_op_move(operand, cond)

        return code

    def parse_instruction(self, inst, inst_label_list, index):
        """
        convert to a 32 bit machine code
        """
        operand = []
        inst = inst.replace('\t', ' ')
        index_op = inst.find(' ')
        op_code = inst[:index_op]
        tmp_operand = inst[index_op:]
        items = tmp_operand.split(',')

        if op_code not in self.instruction_dict:
            if self.inst_extension:
                if op_code not in self.inst_extension.instruction_dict:
                    raise ValueError('instruction op code not exist: ' + op_code)
            else:
                raise ValueError(
                    'instruction op code not exist: ' + op_code + '\n you may need to include an extension module')

        for each in items:
            each = each.lstrip().rstrip()
            each = each.replace('{', '')
            each = each.replace('}', '')
            if each == 'sp':
                each = 'r31'
            if each == 'lr':
                each = 'r30'
            if each == 'pc':
                each = 'r29'
            if each == 'st':
                each = 'r28'
            if each.startswith('#'):
                if '0x' in each:
                    tmp = int(each[1:], 16)
                    each = '#' + str(tmp)
                if '0b' in each:
                    tmp = int(each[1:], 2)
                    each = '#' + str(tmp)
            operand.append(each)

        try:
            if op_code in self.instruction_dict:
                code = self.parse_op(op_code, operand, inst_label_list, index)
            else:
                if self.inst_extension:
                    code = self.inst_extension.parse_op(op_code, operand, inst_label_list, index)
                else:
                    raise ValueError('the extension module was not loaded properly')
        except:
            raise ValueError('parse_op error with: ' + op_code + ', ' + str(operand) + ', ' + str(index))

        if code >= 0x100000000 and op_code != 'macro':
            raise ValueError('parsed instruction code - ' + str(code) + ' is out of range: ' + op_code + ', ' + str(
                operand) + ', ' + str(index))

        code_str = '0x{:08x}'.format(code)
        return code_str

    def strip_content(self, content):
        """
        strip out the unrelated content
        """
        index_start = content.find('/*')
        while index_start >= 0:
            index_end = content.find('*/')
            if index_end < 0:
                raise ValueError('no matched */ found')
            replace_str = content[index_start:index_end + 2]
            content = content.replace(replace_str, '')

            index_start = content.find('/*')

        buf = io.StringIO(content)
        tmp_content = ''
        line = buf.readline()
        while line != '':
            tmp_line = line.lstrip()

            if '//' in tmp_line:
                tmp_line = tmp_line[:tmp_line.find('//')] + '\n'

            if tmp_line.startswith('.'):
                tmp_content += ''
            else:
                if tmp_line != '' and tmp_line != '\n':
                    tmp_content += tmp_line
            line = buf.readline()

        return tmp_content

    def merge_instruction(self, inst_list):
        """
        merge the consecutive instructions into a single one if applicable
        """
        instruction_list = InstFuncLabel()

        index = 0
        while index < inst_list.length():
            inst = inst_list.list_inst[index]
            label = inst_list.list_label[index]

            # operand = []
            inst = inst.replace('\t', ' ')
            index_op = inst.find(' ')
            if index_op < 0:
                op_code = inst
                operand = ''
            else:
                op_code = inst[:index_op]
                operand = inst[index_op:]

            tmp_index = index
            if self.inst_extension:
                if op_code in self.inst_extension.instruction_dict_merge:
                    tmp_index = index + 1
                    while tmp_index < inst_list.length():
                        tmp_inst = inst_list.list_inst[tmp_index].replace('\t', ' ')
                        tmp_index_op = tmp_inst.find(' ')
                        tmp_op_code = tmp_inst[:tmp_index_op]
                        tmp_operand = tmp_inst[tmp_index_op:]
                        if self.inst_extension.merge(op_code, operand, tmp_op_code, tmp_operand):
                            operand += (',' + tmp_operand)
                            tmp_index += 1
                        else:
                            break
                else:
                    tmp_index += 1
            else:
                tmp_index += 1

            inst = op_code + ' ' + operand
            instruction_list.add(inst, label)
            index = tmp_index

        return instruction_list

    def split_instruction(self, inst_list):
        instruction_list = InstFuncLabel()
        print('inst_list:', inst_list)
        index = 0
        while index < inst_list.length():
            inst = inst_list.list_inst[index]
            label = inst_list.list_label[index]

            # operand = []
            inst = inst.replace('\t', ' ')
            index_op = inst.find(' ')
            if index_op < 0:
                op_code = inst
                operand = ''
            else:
                op_code = inst[:index_op]
                operand = inst[index_op:]

            if op_code in self.instruction_dict_split:
                if op_code == 'setr':
                    operand = operand.split(',')
                    new_operand = []
                    for each in operand:
                        each = each.lstrip().rstrip()
                        each = each.replace('{', '')
                        each = each.replace('}', '')
                        new_operand.append(each)
                    result = self.parse_op_setr(new_operand)
                    op_code_0 = 'setrh'
                    operand_0 = result[0]
                    op_code_1 = 'setrl'
                    operand_1 = result[1]
                    inst0 = op_code_0 + ' ' + operand_0[0] + ',' + operand_0[1]
                    inst1 = op_code_1 + ' ' + operand_1[0] + ',' + operand_1[1]
                    instruction_list.add(inst0, label)
                    instruction_list.add(inst1, '')
            else:
                instruction_list.add(inst, label)
            index += 1
        return instruction_list

    def validate_instruction(self, inst_list):
        label_list = inst_list.list_label
        # print(label_list)
        stripped_list = list(filter(None, label_list))
        # print(stripped_list)
        no_duplicated_list = list(set(stripped_list))
        # print(no_duplicated_list)

        if len(stripped_list) != len(no_duplicated_list):
            for each in no_duplicated_list:
                stripped_list.remove(each)

            print('********************************')
            print("found duplicated labels: " + str(stripped_list))
            print('********************************\n')
            return False

        return True

    def syntax_to_instruction(self, content, hex_file, c_file, h_file):
        """
        convert the syntax to detailed instruction 
        """
        buf = io.StringIO(content)
        tmp_content = ''
        instruction_list = InstFuncLabel()

        line = buf.readline()
        label = ''
        while line != '':

            tmp_line = line.lstrip()
            tmp_line = tmp_line.rstrip()
            # function or label
            if tmp_line.endswith(':'):
                label = tmp_line[0:-1]
                if ' ' in label:
                    raise ValueError('invalid label with space in "' + label + '"')
            else:
                # change to lower case
                tmp_line = tmp_line.lower()
                instruction_list.add(tmp_line, label)
                label = ''
            line = buf.readline()

        # check the validity of instructions
        if not self.validate_instruction(instruction_list):
            raise ValueError('invalid instruction set')

        instruction_list = self.split_instruction(instruction_list)
        # merge the consecutive ones
        instruction_list = self.merge_instruction(instruction_list)

        for i in range(instruction_list.length()):
            inst = instruction_list.list_inst[i]
            label = instruction_list.list_label[i]
            if label.startswith('__'):
                tmp_content += '                 // ' + label + ':\n'
            elif label != '':
                tmp_content += ('};\n\n')
                tmp_content += ('const uint32_t ' + label + '[] = {\n')
                # save into the .h file
                if h_file:
                    h_file.write('extern const uint32_t ' + label + '[];\n')

            code_str = self.parse_instruction(inst, instruction_list, i)
            tmp_content += ('    ' + code_str + ',' + '  //     ' + inst + '\n')
            # save into the hex file
            if hex_file:
                hex_file.write(code_str[2:] + '\n')

        tmp_content += ('};\n\n')

        tmp_content = tmp_content.replace('};', '', 1)
        # save into the .c file
        if c_file:
            c_file.write(tmp_content)


def read_from_file(file_path):
    file_path = os.path.abspath(file_path)
    f = open(file_path, 'r')
    s = f.read()
    return s


def parse_args():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument('-i', type=str, required=True,
                            help='path to input file or a file list separated by commas.')
    arg_parser.add_argument('-o', type=str, default=argparse.SUPPRESS,
                            help='path to output file.')
    arg_parser.add_argument('-f', type=str, default=argparse.SUPPRESS,
                            help='specified output format. Can be [ hex / c / h ] or any combination of the three(separated by commas). Default with .c & .h files output.')
    args = vars(arg_parser.parse_args())
    return args


if __name__ == "__main__":
    debug_flag = False
    if debug_flag:
        args = {}
        args["i"] = "test_debug.s"
        args["o"] = "test_debug"
        args['f'] = "c"
    else:
        args = parse_args()
        print('args: ', args)
    input = args['i']
    formats = {'hex': 0, 'h': 0, 'c': 0}
    h_file = None
    c_file = None
    hex_file = None

    inst_parser = InstructionParser(True)

    if 'o' in args:
        output = args['o']
    else:
        if input.find('.'):
            output = input[:input.find('.')]
        else:
            output = input

    if 'f' in args:
        ls = args['f'].split(',')
        for each in ls:
            if each in formats:
                formats[each] = 1
    else:
        formats['h'] = 1
        formats['c'] = 1

    if formats['h']:
        h_file = open(output + '.h', 'w')
        # add a prefix to head file
        for each in prefix_h:
            h_file.write(each)

    if formats['c']:
        c_file = open(output + '.c', 'w')
        # add a prefix to c file
        for each in prefix_c:
            c_file.write(each)

    if formats['hex']:
        hex_file = open(output + '.hex', 'w')
        # add a prefix to hex format file
        for each in prefix_hex:
            if each.startswith('0x'):
                hex_file.write(each[2:] + '\n')
            else:
                each = each.lower()
                hex_file.write(inst_parser.parse_instruction(each, [], 0)[2:] + '\n')

    if '*.s' in args['i']:
        inputs = glob.glob('*.s')
    else:
        inputs = args['i'].split(',')  # 寐幻寐睹犅该?input>.s潞寐趁寐宦该?hex/.h/.c碌妹猫妹陈Ｂ猜幻掳妹趁妹裁妹寐Ｂ棵妹潞枚妹赂妹猫录?
    print("The following files will be parsed: " + str(inputs))

    for each in inputs:
        content = read_from_file(each)
        content_stripped = inst_parser.strip_content(content)
        inst_parser.syntax_to_instruction(content_stripped, hex_file, c_file, h_file)

    # add a suffix to head file
    if formats['h']:
        for each in suffix_h:
            h_file.write(each)

    # add a suffix to c file
    if formats['c']:
        for each in suffix_c:
            c_file.write(each)

    # add a suffix to hex file
    if formats['hex']:
        for each in suffix_hex:
            if each.startswith('0x'):
                hex_file.write(each[2:] + '\n')
            else:
                each = each.lower()
                hex_file.write(inst_parser.parse_instruction(each, [], 0)[2:] + '\n')

    if formats['hex']:
        hex_file.close()
        print('--- ' + output + '.hex generated')
    if formats['c']:
        c_file.close()
        print('--- ' + output + '.c generated')
    if formats['h']:
        h_file.close()
        print('--- ' + output + '.h generated')


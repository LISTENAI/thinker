import numpy as np
import math

def vector_mul_param(funcname = None, filename = None):
    i_precision = 8
    o_precision = 32
    i_addr_p0 = 0
    i_addr_p1 = 11
    i_precision_hyp = i_precision
    o_addr = 1
    cfg_shift_type = 0
    cfg_shift = 7
    cfg_size = 105
    # 1. add vector_sum mode for vector add
    # 2. modify vector_dot
    cfg_check_type = np.array(['vector_dot','vector_mul','vector_scale','vector_sum'])
    id = 1
    cfg_offset = 66

    #######################################
    ####### calculate NPU parameter #######
    #######################################
    in_num = np.ceil(cfg_size * i_precision / 64)
    in_mask = np.mod(cfg_size * i_precision,64) / 8
    ou_num = cfg_size * o_precision / 8
    if (i_precision == 8):
        iow_bw = 64 * o_precision / i_precision / 2
    else:
        iow_bw = 64 * o_precision / i_precision

    if (i_precision == 8):
        intval = 1
    else:
        intval = 0

    com_shift = cfg_shift + 64 * cfg_shift_type
    if (i_precision == 8 and i_precision_hyp == 4):
        p1_dtype = 1
    elif (i_precision == 16 and i_precision_hyp == 8):
        p1_dtype = 2
    elif (i_precision == 32 and i_precision_hyp == 8):
        p1_dtype = 3
    elif (i_precision == 32 and i_precision_hyp == 16):
        p1_dtype = 4
    else:
        p1_dtype = 0

    p1_addr_delta = 16 / (i_precision / i_precision_hyp)
    ####  recombine cnt0,cnt1,cnt2,cnt3 max value  ####
    r8_value_low = np.mod(in_num,256) + np.mod(intval,256) * 2 ** 8
    r9_value_low = int(np.floor(in_num / 256)) + int(np.floor(intval / 256)) * 2 ** 8
    ####################### generate mva config file ##########################
    fid1 = open(filename,'w')
    fid1.write('%s:\n' % (funcname))

    fid1.write("rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n")
    fid1.write("ldm r0, {r0-r6}\n")
    fid1.write('mov r7, r5 \n')
    fid1.write('lsr r7, #4 \n')
    fid1.write('and r5, #0x03 \n')

    fid1.write('//-------------- connect -----------------\n' % ())
    fid1.write('mnts sel=p-rd0,rd=iord0\n' % ())
    fid1.write('mnts sel=io-rd0,inside=m0p0,outside=prd0\n' % ())
    fid1.write('mnts sel=mas0-1,p0-iodat=iord0\n' % ())
    # if (str(cfg_check_type) == str('vector_scale')):
    #     if 8 == (i_precision):
    #         fid1.write('setrl r8, #0x%02x%02x \n' % (cfg_offset,cfg_offset))
    #         fid1.write('setrh r8, #0x%02x%02x \n' % (cfg_offset,cfg_offset))
    #     elif 32 == (i_precision):
    #         fid1.write('setrl r8, #0x%x       \n' % (np.mod(cfg_offset,2 ** 16)))
    #         fid1.write('setrh r8, #0x%x       \n' % (int(np.floor(cfg_offset / 2 ** 16))))
    #     fid1.write('mnts sel=mas0-2,p1-iodat=r8  \n' % ())
    # elif (str(cfg_check_type) == str('vector_sum')):
    #     if 8 == (i_precision):
    #         fid1.write('setrl r8, #0x%02x%02x \n' % (1,1))
    #         fid1.write('setrh r8, #0x%02x%02x \n' % (1,1))
    #     elif 32 == (i_precision):
    #         fid1.write('setrl r8, #0x%x       \n' % (1))
    #         fid1.write('setrh r8, #0x%x       \n' % (0))
    #     fid1.write('mnts sel=mas0-2,p1-iodat=r8  \n' % ())
    # else:
    #     fid1.write('mnts sel=p-rd1,rd=iord1\n' % ())
    #     fid1.write('mnts sel=io-rd1,inside=m0p1,outside=prd1\n' % ())
    #     fid1.write('mnts sel=mas0-2,p1-iodat=iord1\n' % ())

    fid1.write('cmp r6, #1 \n')
    fid1.write('beq __vector_scale_branch0\n' % ())
    fid1.write('cmp r6, #3 \n')
    fid1.write('beq __vector_sum_branch0\n' % ())
    fid1.write('__vector_mul_branch0:\n' % ())
    fid1.write('mnts sel=p-rd1,rd=iord1\n' % ())
    fid1.write('mnts sel=io-rd1,inside=m0p1,outside=prd1\n' % ())
    fid1.write('mnts sel=mas0-2,p1-iodat=iord1\n' % ())
    fid1.write('b __vector_branch0_end\n' % ())

    fid1.write('__vector_scale_branch0:\n' % ())
    fid1.write('cmp r5, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #9 \n')
    fid1.write('mov r8, r1 \n')
    fid1.write('lsl r1, #8 \n')
    fid1.write('orr r8, r1 \n')
    fid1.write('lsl r1, #8 \n')
    fid1.write('orr r8, r1 \n')
    fid1.write('lsl r1, #8 \n')
    fid1.write('orr r8, r1 \n')
    fid1.write('b #2 \n')
    fid1.write('mov r8, r1 \n')
    fid1.write('mnts sel=mas0-2,p1-iodat=r8  \n' % ())
    fid1.write('b __vector_branch0_end\n' % ())

    fid1.write('__vector_sum_branch0:\n' % ())
    fid1.write('cmp r5, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #4 \n')
    fid1.write('setrl r8, #0x%02x%02x \n' % (1,1))
    fid1.write('setrh r8, #0x%02x%02x \n' % (1,1))
    fid1.write('b #3 \n')
    fid1.write('setrl r8, #0x%x       \n' % (1))
    fid1.write('setrh r8, #0x%x       \n' % (0))
    fid1.write('mnts sel=mas0-2,p1-iodat=r8  \n' % ())
    # fid1.write('b __vector_branch0_end\n' % ())
    
    fid1.write('__vector_branch0_end:\n' % ())

    fid1.write('mnts sel=pe,row=m0l,col=m0h\n' % ())
    fid1.write('mnts sel=io-wr,din=pe\n' % ())
    fid1.write('mnts sel=p-wr,wr=iowr\n' % ())
    fid1.write('//-------------- master config ---------------\n' % ())
    # fid1.write('setrl r8, #%d   //S\n' % (r8_value_low))
    # fid1.write('setrl r9, #%d   //T\n' % (r9_value_low))
    fid1.write('mov r8, r3 \n')
    fid1.write('cmp r5, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #8 \n')
    fid1.write('add r8, #7 \n')
    fid1.write('lsr r8, #3 \n')
    fid1.write('mov r9, r8 \n')
    fid1.write('and r8, #0xff \n')
    fid1.write('add r8, #256 \n')
    fid1.write('lsr r9, #8 \n')
    fid1.write('b #6 \n')
    fid1.write('add r8, #1 \n')
    fid1.write('lsr r8, #1 \n')
    fid1.write('mov r9, r8 \n')
    fid1.write('and r8, #0xff \n')
    fid1.write('lsr r9, #8 \n')

    fid1.write('setrl r10,#8    //SADDR\n' % ())
    # fid1.write('setrl r14,#%d   //P0-BASEADDR\n' % (np.mod(i_addr_p0,2 ** 16)))
    # fid1.write('setrh r14,#%d                \n' % (int(np.floor(i_addr_p0 / 2 ** 16))))
    fid1.write('mov r14, r0 \n')

    fid1.write('ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n' % ())
    fid1.write('ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n' % ())
    fid1.write('ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
    fid1.write('setrl r10,#8   //SADDR\n' % ())
    # fid1.write('setrl r14,#%d   //P0-BASEADDR\n' % (np.mod(i_addr_p1,2 ** 16)))
    # fid1.write('setrh r14,#%d                \n' % (int(np.floor(i_addr_p1 / 2 ** 16))))
    fid1.write('mov r14, r1 \n')

    fid1.write('ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
    # fid1.write('setrl r15,#%d                \n' % ((0 + in_mask * 2 ** 4) * 2 ** 8))
    fid1.write('mov r15, r3 \n')
    fid1.write('cmp r5, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #3 \n')
    fid1.write('lsl r15, #3 \n')
    fid1.write('b #2 \n')
    fid1.write('lsl r15, #5 \n')
    fid1.write('and r15, #0x3f \n')
    fid1.write('lsr r15, #3 \n')
    fid1.write('lsl r15, #12 \n')
    
    fid1.write('ares mode=master,sel=select3,sel_data_sour4\n' % ())
    fid1.write('//-------------- pe config ---------------\n' % ())
    # fid1.write('setrh r23, #%d       // SHIFT\n' % (com_shift))
    # fid1.write('setrl r23, #0       \n' % ())
    fid1.write('mov r23, r4 \n')
    fid1.write('lsl r23, #16 \n')

    # if (str(cfg_check_type) == str('vector_dot') or str(cfg_check_type) == str('vector_sum')):
    #     if 8 == (i_precision):
    #         fid1.write('setrl r24, #0x0000  // MMAC0\n' % ())
    #         fid1.write('setrl r25, #0x0000\n' % ())
    #         fid1.write('setrl r26, #0xc044\n' % ())
    #         fid1.write('setrh r26, #0x00%x2\n' % (log2(o_precision) - 3))
    #         fid1.write('mov   r27, #0x%x\n' % (np.ceil(cfg_size / 8) - 1))
    #         fid1.write('dprc  mmac0=1\n' % ())
    #         #fprintf(fid1,'dprc  outlayer=l4,layer3-mode=0,intgnet=l3,intgnet-mode=1\n');
    #         fid1.write('dprc  comshift=l4,outlayer=l6,outlayer-mode=%d,layer3-mode=0,intgnet=l3,intgnet-mode=1\n' % (6 - log2(o_precision)))
    #     elif 32 == (i_precision):
    #         fid1.write('setrl r24, #0x2202  // MMAC0\n' % ())
    #         fid1.write('setrl r25, #0x0000\n' % ())
    #         fid1.write('setrl r26, #0xc022\n' % ())
    #         #fprintf(fid1,'setrh r26, #0x0023\n');
    #         fid1.write('setrh r26, #0x01%x3\n' % (log2(o_precision) - 3))
    #         fid1.write('mov   r27, #0x%x\n' % (np.ceil(cfg_size / 2) - 1))
    #         fid1.write('dprc  mmac0=1\n' % ())
    #         #fprintf(fid1,'dprc  outlayer=l4,layer3-mode=1,addtree=l3,intgnet=l5,intgnet-mode=2\n');
    #         fid1.write('dprc  comshift=l4,outlayer=l6,outlayer-mode=%d,layer3-mode=1,addtree=l3,intgnet=l5,intgnet-mode=2\n' % (6 - log2(o_precision)))
    # else:
    #     if 8 == (i_precision):
    #         fid1.write('setrl r24, #0x7700  // MMAC0\n' % ())
    #         fid1.write('setrl r25, #0x0000\n' % ())
    #         fid1.write('setrl r26, #0x4044\n' % ())
    #         fid1.write('setrh r26, #0x04%x2\n' % (log2(o_precision) - 3))
    #         fid1.write('dprc  mmac0=1\n' % ())
    #         fid1.write('dprc  comshift=l4,outlayer=l6,outlayer-mode=%d,layer3-mode=3,intgnet=l3,intgnet-mode=1\n' % (6 - log2(o_precision)))
    #     elif 32 == (i_precision):
    #         fid1.write('setrl r24, #0x2202  // MMAC0\n' % ())
    #         fid1.write('setrl r25, #0x0000\n' % ())
    #         fid1.write('setrl r26, #0xc022\n' % ())
    #         fid1.write('setrh r26, #0x00%x3\n' % (log2(o_precision) - 3))
    #         fid1.write('dprc  mmac0=1\n' % ())
    #         fid1.write('dprc  comshift=l5,outlayer=l6,outlayer-mode=%d,layer3-mode=1,addtree=l3\n' % (6 - log2(o_precision)))
    
    fid1.write('cmp r6, #2 \n')
    fid1.write('beq __vector_dot_sum_branch1\n' % ())
    fid1.write('cmp r6, #3 \n')
    fid1.write('beq __vector_dot_sum_branch1\n' % ())
    fid1.write('__vector_mul_branch1:\n' % ())
    fid1.write('cmp r5, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #14 \n')
    fid1.write('setrl r24, #0x7700  // MMAC0\n')
    fid1.write('setrl r25, #0x0000\n')
    fid1.write('setrl r26, #0x4044\n')
    fid1.write('cmp r7, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #5 \n')
    fid1.write('setrh r26, #0x0402\n')
    fid1.write('dprc  mmac0=1\n')
    fid1.write('dprc  comshift=l4,outlayer=l6,outlayer-mode=3,layer3-mode=3,intgnet=l3,intgnet-mode=1\n')
    fid1.write('b #4 \n')
    fid1.write('setrh r26, #0x0422\n')
    fid1.write('dprc  mmac0=1\n')
    fid1.write('dprc  comshift=l4,outlayer=l6,outlayer-mode=1,layer3-mode=3,intgnet=l3,intgnet-mode=1\n')
    fid1.write('b #13 \n')
    fid1.write('setrl r24, #0x2202  // MMAC0\n')
    fid1.write('setrl r25, #0x0000\n')
    fid1.write('setrl r26, #0xc022\n')
    fid1.write('cmp r7, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #5 \n')
    fid1.write('setrh r26, #0x0003\n')
    fid1.write('dprc  mmac0=1\n')
    fid1.write('dprc  comshift=l5,outlayer=l6,outlayer-mode=3,layer3-mode=1,addtree=l3\n')
    fid1.write('b #4 \n')
    fid1.write('setrh r26, #0x0023\n')
    fid1.write('dprc  mmac0=1\n')
    fid1.write('dprc  comshift=l5,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3\n')
    fid1.write('b __vector_branch1_end\n' % ())

    fid1.write('__vector_dot_sum_branch1:\n' % ())
    fid1.write('cmp r5, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #18 \n')
    fid1.write('setrl r24, #0x0000  // MMAC0\n')
    fid1.write('setrl r25, #0x0000\n')
    fid1.write('setrl r26, #0xc044\n')
    fid1.write('mov r27, r3 \n')
    fid1.write('add r27, #7 \n')
    fid1.write('lsr r27, #3 \n')
    fid1.write('sub r27, #1 \n')
    fid1.write('cmp r7, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #5 \n')
    fid1.write('setrh r26, #0x0002\n')
    fid1.write('dprc  mmac0=1\n')
    fid1.write('dprc  comshift=l4,outlayer=l6,outlayer-mode=3,layer3-mode=0,intgnet=l3,intgnet-mode=1\n')
    fid1.write('b #4 \n')
    fid1.write('setrh r26, #0x0022\n')
    fid1.write('dprc  mmac0=1\n')
    fid1.write('dprc  comshift=l4,outlayer=l6,outlayer-mode=1,layer3-mode=0,intgnet=l3,intgnet-mode=1\n')
    fid1.write('b #23 \n')
    fid1.write('setrl r24, #0x2202  // MMAC0\n')
    fid1.write('setrl r25, #0x0000\n')
    fid1.write('setrl r26, #0xc022\n')
    fid1.write('mov r27, r3 \n')
    fid1.write('add r27, #1 \n')
    fid1.write('lsr r27, #1 \n')
    fid1.write('sub r27, #1 \n')
    fid1.write('cmp r7, #0x04 \n')  # 0x01:8bit, 0x03:32bit, 0x04:64bit
    fid1.write('beq #11 \n')
    fid1.write('cmp r7, #0x03 \n')
    fid1.write('beq #5 \n')
    fid1.write('setrh r26, #0x0103\n')
    fid1.write('dprc  mmac0=1\n')
    fid1.write('dprc  comshift=l4,outlayer=l6,outlayer-mode=3,layer3-mode=1,addtree=l3,intgnet=l5,intgnet-mode=2\n')
    fid1.write('b #8 \n')
    fid1.write('setrh r26, #0x0123\n')
    fid1.write('dprc  mmac0=1\n')
    fid1.write('dprc  comshift=l4,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3,intgnet=l5,intgnet-mode=2\n')
    fid1.write('b #4 \n')
    fid1.write('setrh r26, #0x0133\n')
    fid1.write('dprc  mmac0=1\n')
    fid1.write('dprc  comshift=l4,outlayer=l6,outlayer-mode=0,layer3-mode=1,addtree=l3,intgnet=l5,intgnet-mode=2\n')

    fid1.write('__vector_branch1_end:\n' % ())

    fid1.write('//-------------- iowr config -----------------\n' % ())
    # fid1.write('setrl r20,#%d   //address low  16bit\n' % (np.mod(o_addr,2 ** 16)))
    # fid1.write('setrh r20,#%d   //address high 16bit\n' % (int(np.floor(o_addr / 2 ** 16))))
    fid1.write('mov r20, r2 \n')

    if (str(cfg_check_type) == str('vector_dot') or str(cfg_check_type) == str('vector_sum')):
        fid1.write('setrl r18,#%d   //channel length low  16bit\n' % (np.mod(o_precision / 8,2 ** 16)))
        fid1.write('setrh r18,#%d   //channel length high 16bit\n' % (int(np.floor(0 / 2 ** 16))))
    else:
        fid1.write('setrl r18,#%d   //channel length low  16bit\n' % (np.mod(ou_num,2 ** 16)))
        fid1.write('setrh r18,#%d   //channel length high 16bit\n' % (int(np.floor(ou_num / 2 ** 16))))

    fid1.write('cmp r6, #2 \n')
    fid1.write('beq __vector_dot_sum_branch2\n' % ())
    fid1.write('cmp r6, #3 \n')
    fid1.write('beq __vector_dot_sum_branch2\n' % ())
    fid1.write('__vector_mul_branch2:\n' % ())
    fid1.write('mov r18, r3 \n')
    fid1.write('cmp r7, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #2 \n')
    fid1.write('b #2 \n')
    fid1.write('lsl r18, #2 \n')
    fid1.write('b __vector_branch2_end\n' % ())

    fid1.write('__vector_dot_sum_branch2:\n' % ())
    fid1.write('cmp r7, #0x04 \n')  # 0x01:8bit, 0x03:32bit, 0x04:64bit
    fid1.write('beq #7 \n')
    fid1.write('cmp r7, #0x03 \n')
    fid1.write('beq #3 \n')
    fid1.write('setrl r18, #1 \n')
    fid1.write('b #4 \n')
    fid1.write('setrl r18, #4 \n')
    fid1.write('b #2 \n')
    fid1.write('setrl r18, #8 \n')
    fid1.write('setrh r18, #0 \n')

    fid1.write('__vector_branch2_end:\n' % ())

    fid1.write('setrl r19,#1    //channel number\n' % ())
    fid1.write('setrl r21,#0    //interval low  16bit\n' % ())
    fid1.write('setrh r21,#0    //interval high 16bit\n' % ())
    # fid1.write('iow bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n' % (iow_bw))
    fid1.write('cmp r5, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #7 \n')
    fid1.write('cmp r7, #0x03 \n')  # 0x01:8bit, 0x03:32bit, 0x04:64bit
    fid1.write('beq #3 \n')
    fid1.write('iow bw=32bit,ch3=0,ch2=0,ch1=0,ch0=1\n')
    fid1.write('b #12 \n')
    fid1.write('iow bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1\n')    
    fid1.write('b #10 \n')
    fid1.write('cmp r7, #0x04 \n')  # 0x01:8bit, 0x03:32bit, 0x04:64bit
    fid1.write('beq #7 \n')
    fid1.write('cmp r7, #0x03 \n')
    fid1.write('beq #3 \n')
    fid1.write('iow bw=16bit,ch3=0,ch2=0,ch1=0,ch0=1\n')
    fid1.write('b #4 \n')
    fid1.write('iow bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n')
    fid1.write('b #2 \n')
    fid1.write('iow bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1\n')

    fid1.write('//--------------------------------------------\n' % ())
    fid1.write('init start-master0\n' % ())
    fid1.write('wait iow\n')
    fid1.write('mov r0, #0\n')
    fid1.write('bl lr\n')
    fid1.close()

if __name__ == "__main__":
    # vector_mul_param("luna_api_vector_mul", "vector_mul.s")
    # vector_mul_param("luna_api_vector_scale", "vector_scale.s")
    vector_mul_param("luna_api_vector_mul_new", "vector_mul_new.s")
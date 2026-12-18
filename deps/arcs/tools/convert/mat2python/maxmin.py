import numpy as np

## max:0x0a, min:0x0b
def vector_maxmin_param(funcname = None, filename = None):
    i_addr = 0
    i_num = 6
    o_addr = 0
    length = 1
    act_type = np.array(['min','max'])

    id = 1
    i_precision = 32
    src_sel = 0

    in_mask = np.mod(length * i_precision,64) / 8
    in_num = np.ceil(length * i_precision / 64)
    in_num_offs = np.mod(length * i_precision,64) / i_precision
    intval = 0
    r8_value_low = np.mod(in_num,256) + np.mod(intval,256) * 2 ** 8
    r9_value_low = int(np.floor(in_num / 256)) + int(np.floor(intval / 256)) * 2 ** 8
    min_mode = str(act_type) == str('min')

    fid1 = open(filename,'w')
    fid1.write('%s:\n' % (funcname))
    fid1.write("rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n")
    fid1.write("ldm r0, {r0-r5}\n")
    fid1.write('mov r6, r5 \n')
    fid1.write('lsr r5, #4 \n')
    fid1.write('and r6, #0x0f \n')

    fid1.write('//-------------- connect -----------------\n' % ())
    if (src_sel == 0):
        fid1.write('mnts sel=p-rd0,rd=iord0 \n' % ())
        fid1.write('mnts sel=io-rd0,inside=m0p0,outside=prd0 \n' % ())
        fid1.write('mnts sel=mas0-1,p0-iodat=iord0 \n' % ())
    else:
        fid1.write('mnts sel=io-ahb,rd=m0p0\n' % ())
        fid1.write('mnts sel=mas0-1,p0-iodat=ioahb\n' % ())

    fid1.write('mnts sel=pe,row=m0l,col=m0h\n' % ())
    fid1.write('mnts sel=io-wr,din=pe\n' % ())
    fid1.write('mnts sel=p-wr,wr=iowr\n' % ())
    fid1.write('//-------------- master config ---------------\n' % ())
    # fid1.write('setrl r8, #%d   //S\n' % (r8_value_low))
    # fid1.write('setrl r9, #%d   //T\n' % (r9_value_low))
    fid1.write('mov r8, r3 \n')
    fid1.write('cmp r5, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #7 \n')
    fid1.write('add r8, #7 \n')
    fid1.write('lsr r8, #3 \n')
    fid1.write('mov r9, r8 \n')
    fid1.write('and r8, #0xff \n')
    fid1.write('lsr r9, #8 \n')
    fid1.write('b #6 \n')
    fid1.write('add r8, #1 \n')
    fid1.write('lsr r8, #1 \n')
    fid1.write('mov r9, r8 \n')
    fid1.write('and r8, #0xff \n')
    fid1.write('lsr r9, #8 \n')

    fid1.write('setrl r10,#8    //SADDR\n' % ())
    # fid1.write('setrl r14,#%d   //P0-BASEADDR\n' % (np.mod(i_addr,2 ** 16)))
    # fid1.write('setrh r14,#%d                \n' % (int(np.floor(i_addr / 2 ** 16))))
    fid1.write('mov r14, r0 \n')
    fid1.write('ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n' % ())
    fid1.write('ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n' % ())
    fid1.write('ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
    fid1.write('ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
    # if 8 == (i_precision):
    #     if (min_mode == 1):
    #         fid1.write('setrl r8,  #0x7f7f   //S\n' % ())
    #         fid1.write('setrh r8,  #0x7f7f   //S\n' % ())
    #     else:
    #         fid1.write('setrl r8,  #0x8080   //S\n' % ())
    #         fid1.write('setrh r8,  #0x8080   //S\n' % ())
    # elif 32 == (i_precision):
    #     if (min_mode == 1):
    #         fid1.write('setrl r8,  #0xffff   //S\n' % ())
    #         fid1.write('setrh r8,  #0x7fff   //S\n' % ())
    #     else:
    #         fid1.write('setrl r8,  #0x0000   //S\n' % ())
    #         fid1.write('setrh r8,  #0x8000   //S\n' % ())
    fid1.write('cmp r5, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #9 \n')
    fid1.write('cmp r6, #0x0A \n')
    fid1.write('beq #4 \n')
    fid1.write('setrl r8,  #0x7f7f   //S\n' % ())
    fid1.write('setrh r8,  #0x7f7f   //S\n' % ())
    fid1.write('b #11 \n')
    fid1.write('setrl r8,  #0x8080   //S\n' % ())
    fid1.write('setrh r8,  #0x8080   //S\n' % ())
    fid1.write('b #8 \n')
    fid1.write('cmp r6, #0x0A \n')
    fid1.write('beq #4 \n')
    fid1.write('setrl r8,  #0xffff   //S\n' % ())
    fid1.write('setrh r8,  #0x7fff   //S\n' % ())
    fid1.write('b #3 \n')
    fid1.write('setrl r8,  #0x0000   //S\n' % ())
    fid1.write('setrh r8,  #0x8000   //S\n' % ())

    # fid1.write('setrl r15,#0x%x000  \n' % (8 + in_mask))
    fid1.write('mov r15, r3 \n')
    fid1.write('cmp r5, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #3 \n')
    fid1.write('lsl r15, #3 \n')
    fid1.write('b #2 \n')
    fid1.write('lsl r15, #5 \n')
    fid1.write('and r15, #0x3f \n')
    fid1.write('lsr r15, #3 \n')
    fid1.write('add r15, #8 \n')
    fid1.write('lsl r15, #12 \n')

    fid1.write('ares mode=master,sel=select3,sel_data_sour4\n' % ())
    fid1.write('//-------------- pe config ---------------\n' % ())
    fid1.write('setrh r23, #0x0    // SHIFT \n' % ())
    fid1.write('setrl r23, #0               \n' % ())
    # if 8 == (i_precision):
    #     fid1.write('setrl r24, #0x5540  // MMAC0 \n' % ())
    #     fid1.write('setrh r24, #0x0005        \n' % ())
    #     fid1.write('setrl r26, #0x%x%x44         \n' % ((2 + int(np.floor(in_num_offs / 4))),(np.mod(in_num_offs,4)) * 4))
    #     fid1.write('setrh r26, #0x%x400         \n' % (min_mode * 8))
    #     fid1.write('mov   r27, #0x%x             \n' % (in_num - 1))
    #     fid1.write('dprc  mmac0=1                \n' % ())
    #     fid1.write('dprc  layer3-mode=0,intgnet=l3,intgnet-mode=5,outlayer=l4\n' % ())
    # elif 32 == (i_precision):
    #     fid1.write('setrl r24, #0x3343  // MMAC0 \n' % ())
    #     fid1.write('setrh r24, #0x0003        \n' % ())
    #     fid1.write('setrl r26, #0x%x%x22         \n' % ((4 + 2 + int(np.floor(in_num_offs / 4))),(np.mod(in_num_offs,4)) * 4))
    #     fid1.write('setrh r26, #0x%x002         \n' % (min_mode * 8))
    #     fid1.write('mov   r27, #0x%x             \n' % (in_num - 1))
    #     fid1.write('dprc  mmac0=1                \n' % ())
    #     fid1.write('dprc  layer3-mode=3,intgnet=l3,intgnet-mode=5,outlayer=l4\n' % ())
    fid1.write('cmp r5, #0x03 \n')  # 0x01:8bit, 0x03:32bit
    fid1.write('beq #27 \n')
    fid1.write('setrl r24, #0x5540  // MMAC0 \n' % ())
    fid1.write('setrh r24, #0x0005        \n' % ())
    fid1.write('mov r26, r3 \n')
    fid1.write('lsl r26, #3 \n')
    fid1.write('and r26, #0x3f \n')
    fid1.write('lsr r26, #3 \n')
    fid1.write('mov r27, r26 \n')
    fid1.write('lsr r26, #2 \n')
    fid1.write('add r26, #2 \n')
    fid1.write('lsl r26, #12 \n')
    fid1.write('orr r26, #0x0044 \n')
    fid1.write('and r27, #0x03 \n')
    fid1.write('lsl r27, #10 \n')
    fid1.write('orr r26, r27 \n')
    fid1.write('cmp r6, #0x0A \n')
    fid1.write('beq #3 \n')
    fid1.write('setrh r26, #0x8400 \n') # min
    fid1.write('b #2 \n')
    fid1.write('setrh r26, #0x0400 \n') # max
    fid1.write('mov r27, r3 \n')
    fid1.write('add r27, #7 \n')
    fid1.write('lsr r27, #3 \n')
    fid1.write('sub r27, #1 \n')
    fid1.write('dprc  mmac0=1                \n' % ())
    fid1.write('dprc  layer3-mode=0,intgnet=l3,intgnet-mode=5,outlayer=l4\n' % ())
    fid1.write('b #26 \n')
    fid1.write('setrl r24, #0x3343  // MMAC0 \n' % ())
    fid1.write('setrh r24, #0x0003        \n' % ())
    fid1.write('mov r26, r3 \n')
    fid1.write('lsl r26, #5 \n')
    fid1.write('and r26, #0x3f \n')
    fid1.write('lsr r26, #5 \n')
    fid1.write('mov r27, r26 \n')
    fid1.write('lsr r26, #2 \n')
    fid1.write('add r26, #6 \n')
    fid1.write('lsl r26, #12 \n')
    fid1.write('orr r26, #0x0022 \n')
    fid1.write('and r27, #0x03 \n')
    fid1.write('lsl r27, #10 \n')
    fid1.write('orr r26, r27 \n')
    fid1.write('cmp r6, #0x0A \n')
    fid1.write('beq #3 \n')
    fid1.write('setrh r26, #0x8002 \n') # min
    fid1.write('b #2 \n')
    fid1.write('setrh r26, #0x0002 \n') # max
    fid1.write('mov r27, r3 \n')
    fid1.write('add r27, #1 \n')
    fid1.write('lsr r27, #1 \n')
    fid1.write('sub r27, #1 \n')
    fid1.write('dprc  mmac0=1                \n' % ())
    fid1.write('dprc  layer3-mode=3,intgnet=l3,intgnet-mode=5,outlayer=l4\n' % ())

    fid1.write('//-------------- iowr config -----------------\n' % ())
    # fid1.write('setrl r20,#%d   //address low  16bit\n' % (np.mod(o_addr,2 ** 16)))
    # fid1.write('setrh r20,#%d   //address high 16bit\n' % (int(np.floor(o_addr / 2 ** 16))))
    fid1.write('mov r20, r2 \n')
    fid1.write('setrl r18,#%d   //channel length low  16bit\n' % (8))
    fid1.write('setrh r18,#%d   //channel length high 16bit\n' % (0))
    fid1.write('setrl r19,#1    //channel number\n' % ())
    fid1.write('setrl r21,#0    //interval low  16bit\n' % ())
    fid1.write('setrh r21,#0    //interval high 16bit\n' % ())
    fid1.write('iow bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n' % ())
    fid1.write('//--------------------------------------------\n' % ())
    fid1.write('init start-master0\n' % ())
    fid1.write('wait iow\n' % ())
    fid1.write('mov r0, #0\n')
    fid1.write('bl lr\n')
    fid1.close()

if __name__ == "__main__":
    vector_maxmin_param("luna_api_vector_maxmin", "vector_maxmin.s")
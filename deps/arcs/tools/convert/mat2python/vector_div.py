######################
## parameter config ##
######################
import numpy as np


def vector_div_param(funcname = None, filename = None):
    i_precision = 32
    o_precision = 32
    i_addr_p0 = 0
    i_addr_p1 = 8
    o_addr = 503
    cfg_shift_type = 0
    cfg_shift = 30
    cfg_size = 32
    cfg_check_type = np.array(['vector_div'])
    id = 1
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

    iter = 3
    intval = 0
    signdet = 1
    com_shift = cfg_shift + 64 * cfg_shift_type
    ####  recombine cnt0,cnt1,cnt2,cnt3 max value  ####
    r8_value_low = np.mod(in_num,256) + np.mod(intval,256) * 2 ** 8
    r9_value_low = int(np.floor(in_num / 256)) + int(np.floor(intval / 256)) * 2 ** 8
    #######################################
    ######## generate NPU asm file ########
    #######################################
    fid1 = open(filename,'w')
    fid1.write('%s:\n' % (funcname))

    fid1.write("rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n")
    fid1.write("ldm r0, {r0-r6}\n")

    fid1.write('//step1 -----------------------------------------\n' % ())
    fid1.write('//memory -----------------------------------------\n' % ())
    fid1.write('memc  mode=1,access=1,grp0=1,grp1=1\n' % ())

    fid1.write('//-------------- connect -----------------\n' % ())
    fid1.write('mnts sel=p-rd0,rd=iord0\n' % ())
    fid1.write('mnts sel=io-rd0,inside=m0p0,outside=prd0\n' % ())
    fid1.write('mnts sel=mas0-1,p0-iodat=iord0\n' % ())
    fid1.write('setrl r8, #0x0000       \n' % ())
    fid1.write('setrh r8, #0x8000       \n' % ())
    fid1.write('mnts sel=mas0-2,p1-iodat=r8  \n' % ())
    fid1.write('mnts sel=pe,row=m0l,col=m0h\n' % ())
    fid1.write('mnts sel=slv0,din=pe\n' % ())
    fid1.write('mnts sel=grp0,lmwr=s0_0\n' % ())
    fid1.write('mnts sel=grp1,lmwr=s0_1\n' % ())
    fid1.write('//-------------- master config ---------------\n' % ())
    # fid1.write('setrl r8, #%d   //S\n' % (r8_value_low))
    # fid1.write('setrl r9, #%d   //T\n' % (r9_value_low))
    fid1.write('mov r8, r3 \n')
    fid1.write('add r8, #1 \n')
    fid1.write('lsr r8, #1 \n')
    fid1.write('mov r9, r8 \n')
    fid1.write('and r8, #0xff \n')
    fid1.write('lsr r9, #8 \n')

    fid1.write('setrl r10,#8    //SADDR\n' % ())
    # fid1.write('setrl r14,#%d   //P0-BASEADDR\n' % (np.mod(i_addr_p0,2 ** 16)))
    # fid1.write('setrh r14,#%d                \n' % (int(np.floor(i_addr_p0 / 2 ** 16))))
    fid1.write('mov r14, r0 \n')

    fid1.write('setrh r17,#%d                \n' % (signdet * 2 ** 11))
    fid1.write('ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n' % ())
    fid1.write('ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n' % ())
    fid1.write('ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
    #fprintf(fid1,'setrl r10,#8   //SADDR\n');
    #fprintf(fid1,'setrl r14,##d   //P0-BASEADDR\n',mod(i_addr_p1,2^16));
    #fprintf(fid1,'setrh r14,##d                \n',floor(i_addr_p1/2^16));
    #fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
    
    # fid1.write('setrl r15,#%d                \n' % ((0 + in_mask * 2 ** 4) * 2 ** 8))
    fid1.write('mov r15, r3 \n')
    fid1.write('lsl r15, #5 \n')
    fid1.write('and r15, #0x3f \n')
    fid1.write('lsr r15, #3 \n')
    fid1.write('lsl r15, #12 \n')

    # fid1.write('setrh r17,#%d                \n' % (signdet * 2 ** 11))
    fid1.write('ares mode=master,sel=select3,sel_data_sour4\n' % ())
    fid1.write('//-------------- pe config ---------------\n' % ())
    fid1.write('setrh r23, #0       // SHIFT \n' % ())
    fid1.write('setrl r23, #0xa080  // PER CH\n' % ())
    fid1.write('setrl r24, #0x2202  // MMAC0 \n' % ())
    fid1.write('setrl r25, #0x0f0f\n' % ())
    fid1.write('setrh r25, #0x0f0f\n' % ())
    fid1.write('setrl r26, #0xc022\n' % ())
    fid1.write('setrh r26, #0x0023\n' % ())
    fid1.write('dprc  mmac0=1\n' % ())
    fid1.write('dprc  comshift=l5,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3\n' % ())
    fid1.write('//--------------slave config--------------\n' % ())
    # fid1.write('setrl r18,#%d     //W[15: 0]\n' % (np.ceil(cfg_size / 2) * 4))
    fid1.write('mov r18, r3 \n')
    fid1.write('add r18, #1 \n')
    fid1.write('lsr r18, #1 \n')
    fid1.write('lsl r18, #2 \n')

    fid1.write('setrh r18,#0      //W[31:16]\n' % ())
    fid1.write('setrl r19,#1      //H[15: 0]\n' % ())
    fid1.write('setrh r19,#0      //H[31:16]\n' % ())
    fid1.write('setrl r20,#1      //C[15: 0]\n' % ())
    fid1.write('setrh r20,#0      //C[31:16]\n' % ())
    fid1.write('setrl r21,#0      //local memory base address\n' % ())
    fid1.write('setrh r21,#0x10   //div en\n' % ())
    fid1.write('dstm0 slave0,mode=normal,precision=2\n' % ())
    fid1.write('dstm0 slave0,inband=128bit,outband=128bit\n' % ())
    fid1.write('//------------------------------------------------\n' % ())
    fid1.write('init start-master0\n' % ())
    fid1.write('wait slave0\n' % ())
    ##########loop##########
    for n in np.arange(1, iter + 1).reshape(-1):
        fid1.write('//step2 -----------------------------------------\n' % ())
        fid1.write('//memory -----------------------------------------\n' % ())
        if np.mod(n,2) == 1:
            fid1.write('memc  mode=1,access=1,grp0=1,grp1=1,grp2=1\n' % ())
            fid1.write('//-------------- connect -----------------\n' % ())
            fid1.write('mnts sel=mas0-1,p0-lmdat0=grp0\n' % ())
            fid1.write('mnts sel=mas0-2,p1-lmdat0=grp1\n' % ())
            fid1.write('mnts sel=pe,row=m0l,col=m0h\n' % ())
            fid1.write('mnts sel=slv0,din=pe\n' % ())
            fid1.write('mnts sel=grp0,lmrd=m0p0_0\n' % ())
            fid1.write('mnts sel=grp1,lmrd=m0p0_1\n' % ())
            fid1.write('mnts sel=grp2,lmwr=s0_0\n' % ())
        else:
            fid1.write('memc  mode=1,access=1,grp0=1,grp3=1,grp2=1\n' % ())
            fid1.write('//-------------- connect -----------------\n' % ())
            fid1.write('mnts sel=mas0-1,p0-lmdat0=grp0\n' % ())
            fid1.write('mnts sel=mas0-2,p1-lmdat0=grp3\n' % ())
            fid1.write('mnts sel=pe,row=m0l,col=m0h\n' % ())
            fid1.write('mnts sel=slv0,din=pe\n' % ())
            fid1.write('mnts sel=grp0,lmrd=m0p0_0\n' % ())
            fid1.write('mnts sel=grp3,lmrd=m0p0_1\n' % ())
            fid1.write('mnts sel=grp2,lmwr=s0_0\n' % ())
        fid1.write('//-------------- master config ---------------\n' % ())
        # fid1.write('setrl r8, #%d   //S\n' % (r8_value_low))
        # fid1.write('setrl r9, #%d   //T\n' % (r9_value_low))
        fid1.write('mov r8, r3 \n')
        fid1.write('add r8, #1 \n')
        fid1.write('lsr r8, #1 \n')
        fid1.write('mov r9, r8 \n')
        fid1.write('and r8, #0xff \n')
        fid1.write('lsr r9, #8 \n')

        fid1.write('setrl r10,#1    //SADDR\n' % ())
        fid1.write('setrl r14,#%d   //P0-BASEADDR\n' % (np.mod(0,2 ** 16)))
        fid1.write('setrh r14,#%d                \n' % (int(np.floor(0 / 2 ** 16))))
        fid1.write('ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n' % ())
        fid1.write('ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n' % ())
        fid1.write('ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
        fid1.write('setrl r10,#1   //SADDR\n' % ())
        fid1.write('setrl r14,#%d   //P0-BASEADDR\n' % (np.mod(0,2 ** 16)))
        fid1.write('setrh r14,#%d                \n' % (int(np.floor(0 / 2 ** 16))))
        fid1.write('setrh r17,#%d                \n' % (0))
        fid1.write('ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
        #fprintf(fid1,'setrl r15,##d                \n',(0+in_mask*2^4)*2^8);
        fid1.write('setrl r15,#%d                \n' % (0))
        # fid1.write('setrh r17,#%d                \n' % (0))
        fid1.write('ares mode=master,sel=select3,sel_data_sour5\n' % ())
        fid1.write('//-------------- pe config ---------------\n' % ())
        fid1.write('setrh r23, #30      // SHIFT \n' % ())
        fid1.write('setrl r23, #0x0040  // DIV_EN\n' % ())
        fid1.write('setrl r24, #0x2202  // MMAC0 \n' % ())
        fid1.write('setrl r25, #0x0f0f\n' % ())
        fid1.write('setrh r25, #0x0f0f\n' % ())
        fid1.write('setrl r26, #0xc022\n' % ())
        fid1.write('setrh r26, #0x0023\n' % ())
        #fprintf(fid1,'setrl r0, #0x0000       // INIT_ACCU \n');
        #fprintf(fid1,'setrh r0, #0x0000       // INIT_ACCU \n');
        #fprintf(fid1,'setrl r1, #0x0000       // INIT_ACCU \n');
        #fprintf(fid1,'setrh r1, #0x2000       // INIT_ACCU \n');
        #fprintf(fid1,'seti reg_mode,reg=r0\n');
        fid1.write('setrl r8, #0x0000       // INIT_BIAS \n' % ())
        fid1.write('setrh r8, #0x0000       // INIT_BIAS \n' % ())
        fid1.write('setrl r9, #0x0000       // INIT_BIAS \n' % ())
        fid1.write('setrh r9, #0x2000       // INIT_BIAS \n' % ())
        fid1.write('dprc  mmac0=1\n' % ())
        fid1.write('dprc  comshift=l4,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3,intgnet=l5,intgnet-mode=2\n' % ())
        fid1.write('//--------------slave config--------------\n' % ())
        # fid1.write('setrl r18,#%d     //W[15: 0]\n' % (cfg_size))
        # fid1.write('setrh r18,#0      //W[31:16]\n' % ())
        fid1.write('mov r18, r3 \n')
        fid1.write('setrl r19,#1      //H[15: 0]\n' % ())
        fid1.write('setrh r19,#0      //H[31:16]\n' % ())
        fid1.write('setrl r20,#1      //C[15: 0]\n' % ())
        fid1.write('setrh r20,#0      //C[31:16]\n' % ())
        fid1.write('setrl r21,#0      //local memory base address\n' % ())
        fid1.write('setrh r21,#0      //div en\n' % ())
        fid1.write('dstm0 slave0,mode=normal,precision=2\n' % ())
        fid1.write('dstm0 slave0,inband=64bit,outband=64bit\n' % ())
        fid1.write('//------------------------------------------------\n' % ())
        fid1.write('init start-master0\n' % ())
        fid1.write('wait slave0\n' % ())
        fid1.write('//step3 -----------------------------------------\n' % ())
        fid1.write('//memory -----------------------------------------\n' % ())
        if np.mod(n,2) == 1:
            fid1.write('memc  mode=1,access=1,grp1=1,grp2=1,grp3=1\n' % ())
            fid1.write('//-------------- connect -----------------\n' % ())
            fid1.write('mnts sel=mas0-1,p0-lmdat0=grp1\n' % ())
            fid1.write('mnts sel=mas0-2,p1-lmdat0=grp2\n' % ())
            fid1.write('mnts sel=pe,row=m0l,col=m0h\n' % ())
            fid1.write('mnts sel=slv0,din=pe\n' % ())
            fid1.write('mnts sel=grp1,lmrd=m0p0_0\n' % ())
            fid1.write('mnts sel=grp2,lmrd=m0p0_1\n' % ())
            fid1.write('mnts sel=grp3,lmwr=s0_0\n' % ())
        else:
            fid1.write('memc  mode=1,access=1,grp3=1,grp2=1,grp1=1\n' % ())
            fid1.write('//-------------- connect -----------------\n' % ())
            fid1.write('mnts sel=mas0-1,p0-lmdat0=grp3\n' % ())
            fid1.write('mnts sel=mas0-2,p1-lmdat0=grp2\n' % ())
            fid1.write('mnts sel=pe,row=m0l,col=m0h\n' % ())
            fid1.write('mnts sel=slv0,din=pe\n' % ())
            fid1.write('mnts sel=grp3,lmrd=m0p0_0\n' % ())
            fid1.write('mnts sel=grp2,lmrd=m0p0_1\n' % ())
            fid1.write('mnts sel=grp1,lmwr=s0_0\n' % ())
        fid1.write('//-------------- master config ---------------\n' % ())
        # fid1.write('setrl r8, #%d   //S\n' % (r8_value_low))
        # fid1.write('setrl r9, #%d   //T\n' % (r9_value_low))
        fid1.write('mov r8, r3 \n')
        fid1.write('add r8, #1 \n')
        fid1.write('lsr r8, #1 \n')
        fid1.write('mov r9, r8 \n')
        fid1.write('and r8, #0xff \n')
        fid1.write('lsr r9, #8 \n')

        fid1.write('setrl r10,#1    //SADDR\n' % ())
        fid1.write('setrl r14,#%d   //P0-BASEADDR\n' % (np.mod(0,2 ** 16)))
        fid1.write('setrh r14,#%d                \n' % (int(np.floor(0 / 2 ** 16))))
        fid1.write('ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n' % ())
        fid1.write('ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n' % ())
        fid1.write('ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
        fid1.write('setrl r10,#1   //SADDR\n' % ())
        fid1.write('setrl r14,#%d   //P0-BASEADDR\n' % (np.mod(0,2 ** 16)))
        fid1.write('setrh r14,#%d                \n' % (int(np.floor(0 / 2 ** 16))))
        fid1.write('setrh r17,#%d                \n' % (0))
        fid1.write('ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
        #fprintf(fid1,'setrl r15,##d                \n',(0+in_mask*2^4)*2^8);
        fid1.write('setrl r15,#%d                \n' % (0))
        # fid1.write('setrh r17,#%d                \n' % (0))
        fid1.write('ares mode=master,sel=select3,sel_data_sour5\n' % ())
        fid1.write('//-------------- pe config ---------------\n' % ())
        fid1.write('setrh r23, #30      // SHIFT \n' % ())
        fid1.write('setrl r23, #0x0000  // DIV_EN\n' % ())
        fid1.write('setrl r24, #0x2202  // MMAC0 \n' % ())
        fid1.write('setrl r25, #0x0000\n' % ())
        fid1.write('setrh r25, #0x0000\n' % ())
        fid1.write('setrl r26, #0xc022\n' % ())
        fid1.write('setrh r26, #0x0023\n' % ())
        fid1.write('dprc  mmac0=1\n' % ())
        fid1.write('dprc  comshift=l5,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3\n' % ())
        fid1.write('//--------------slave config--------------\n' % ())
        # fid1.write('setrl r18,#%d     //W[15: 0]\n' % (cfg_size))
        # fid1.write('setrh r18,#0      //W[31:16]\n' % ())
        fid1.write('mov r18, r3 \n')
        fid1.write('setrl r19,#1      //H[15: 0]\n' % ())
        fid1.write('setrh r19,#0      //H[31:16]\n' % ())
        fid1.write('setrl r20,#1      //C[15: 0]\n' % ())
        fid1.write('setrh r20,#0      //C[31:16]\n' % ())
        fid1.write('setrl r21,#0      //local memory base address\n' % ())
        fid1.write('setrh r21,#0      //div en\n' % ())
        fid1.write('dstm0 slave0,mode=normal,precision=2\n' % ())
        fid1.write('dstm0 slave0,inband=64bit,outband=64bit\n' % ())
        fid1.write('//------------------------------------------------\n' % ())
        fid1.write('init start-master0\n' % ())
        fid1.write('wait slave0\n' % ())

    ##########end##########
    fid1.write('//step4 -----------------------------------------\n' % ())
    fid1.write('//memory -----------------------------------------\n' % ())
    if np.mod(iter, 2) == 1:
        fid1.write('memc  mode=1,access=1,grp3=1\n' % ())
        fid1.write('//-------------- connect -----------------\n' % ())
        fid1.write('mnts sel=grp3,lmrd=m0p0_0\n' % ())
        fid1.write('mnts sel=mas0-1,p0-iodat=iord0,p0-lmdat0=grp3\n' % ())
    else:
        fid1.write('memc  mode=1,access=1,grp1=1\n' % ())
        fid1.write('//-------------- connect -----------------\n' % ())
        fid1.write('mnts sel=grp1,lmrd=m0p0_0\n' % ())
        fid1.write('mnts sel=mas0-1,p0-iodat=iord0,p0-lmdat0=grp1\n' % ())

    fid1.write('mnts sel=p-rd0,rd=iord0\n' % ())
    fid1.write('mnts sel=io-rd0,inside=3,outside=prd0\n' % ())
    fid1.write('mnts sel=p-rd1,rd=iord1\n' % ())
    fid1.write('mnts sel=io-rd1,inside=m0p1,outside=prd1\n' % ())
    fid1.write('mnts sel=mas0-2,p1-iodat=iord1\n' % ())
    fid1.write('mnts sel=pe,row=m0l,col=m0h\n' % ())
    fid1.write('mnts sel=io-wr,din=pe\n' % ())
    fid1.write('mnts sel=p-wr,wr=iowr\n' % ())
    fid1.write('//-------------- master config ---------------\n' % ())
    #fprintf(fid1,'setrl r8, ##d   //S\n',0);
    #fprintf(fid1,'setrl r9, ##d   //T\n',0);
    #fprintf(fid1,'setrh r8, ##d   //S\n',r8_value_low);
    #fprintf(fid1,'setrh r9, ##d   //T\n',r9_value_low);
    # fid1.write('setrl r8, #%d   //S\n' % (r8_value_low))
    # fid1.write('setrl r9, #%d   //T\n' % (r9_value_low))
    fid1.write('mov r8, r3 \n')
    fid1.write('add r8, #1 \n')
    fid1.write('lsr r8, #1 \n')
    fid1.write('mov r9, r8 \n')
    fid1.write('and r8, #0xff \n')
    fid1.write('lsr r9, #8 \n')

    fid1.write('setrl r10,#1    //SADDR\n' % ())
    fid1.write('setrl r14,#%d   //LM-BASEADDR\n' % (np.mod(0,2 ** 16)))
    fid1.write('setrh r14,#%d                \n' % (int(np.floor(0 / 2 ** 16))))
    fid1.write('ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n' % ())
    fid1.write('ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n' % ())
    #fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000001]\n');
    fid1.write('ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
    fid1.write('setrl r10,#8   //SADDR\n' % ())
    # fid1.write('setrl r14,#%d   //P1-BASEADDR\n' % (np.mod(i_addr_p1,2 ** 16)))
    # fid1.write('setrh r14,#%d                \n' % (int(np.floor(i_addr_p1 / 2 ** 16))))
    fid1.write('mov r14, r1 \n')

    fid1.write('setrl r17,#%d                \n' % (0))
    fid1.write('setrh r17,#%d                \n' % (signdet * 2 ** 11 + 1 * 2 ** 12))
    fid1.write('ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
    # fid1.write('setrl r14,#%d   //P0-BASEADDR\n' % (np.mod(i_addr_p0,2 ** 16)))
    # fid1.write('setrh r14,#%d                \n' % (int(np.floor(i_addr_p0 / 2 ** 16))))
    fid1.write('mov r14, r0 \n')

    #fprintf(fid1,'setrl r15,##d                \n',(0+in_mask*2^4)*2^8);
    # fid1.write('setrl r17,#%d                \n' % (0))
    # fid1.write('setrh r17,#%d                \n' % (signdet * 2 ** 11 + 1 * 2 ** 12))
    fid1.write('ares mode=master,sel=select3,sel_data_sour6\n' % ())
    fid1.write('//-------------- pe config ---------------\n' % ())
    fid1.write('setrl r8,  #29      // SHIFT_DELT \n' % ())
    # fid1.write('setrh r23, #%d      // SHIFT \n' % (com_shift))
    fid1.write('mov r23, r4 \n')
    fid1.write('lsl r23, #16 \n')

    fid1.write('setrl r23, #0xa088  // PER CH\n' % ())
    fid1.write('setrl r24, #0x2202  // MMAC0 \n' % ())
    fid1.write('setrl r25, #0x0000\n' % ())
    fid1.write('setrh r25, #0x0000\n' % ())
    fid1.write('setrl r26, #0xc022\n' % ())
    fid1.write('setrh r26, #0x0023\n' % ())
    fid1.write('dprc  mmac0=1\n' % ())
    fid1.write('dprc  comshift=l5,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3\n' % ())
    fid1.write('//-------------- iowr config -----------------\n' % ())
    # fid1.write('setrl r20,#%d   //address low  16bit\n' % (np.mod(o_addr,2 ** 16)))
    # fid1.write('setrh r20,#%d   //address high 16bit\n' % (int(np.floor(o_addr / 2 ** 16))))
    fid1.write('mov r20, r2 \n')

    # fid1.write('setrl r18,#%d   //channel length low  16bit\n' % (np.mod(ou_num,2 ** 16)))
    # fid1.write('setrh r18,#%d   //channel length high 16bit\n' % (int(np.floor(ou_num / 2 ** 16))))
    fid1.write('mov r18, r3 \n')
    fid1.write('lsl r18, #2 \n')

    fid1.write('setrl r19,#1    //channel number\n' % ())
    fid1.write('setrl r21,#0    //interval low  16bit\n' % ())
    fid1.write('setrh r21,#0    //interval high 16bit\n' % ())
    fid1.write('iow bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n' % (iow_bw))
    fid1.write('init start-master0\n' % ())
    fid1.write('wait iow\n' % ())
    fid1.write('mov r0, #0\n')
    fid1.write('bl lr\n')
    fid1.close()

if __name__ == "__main__":
    vector_div_param("luna_api_vector_div", "vector_div.s")

######################
## parameter config ##
######################
import numpy as np
infmap_w = 11
infmap_h = 12
infmap_c = 7
kernel_w = 4
kernel_h = 3
kernel_n = 11
paddin_wl = 1
paddin_wr = 1
paddin_ht = 2
paddin_hb = 1
rscale = 0
i_addr = 0
o_addr = 0
o_precision = 32
bias = 0
relu = 0
prelu = 0
prelu_param = 0
bit4_en = 0
loop_num = 1

oufmap_w = 15
oufmap_h = 11

stride_w_d = 2
stride_h_d = 2

stride_w = 1
stride_h = 1

############# generate mva config file #######################
infmap_h_all = infmap_h
oufmap_h_all = oufmap_h
infmap_h = infmap_h_all / loop_num
paddin_ht_1st = paddin_ht
if (kernel_h == 1):
    overlap_num = 0
    paddin_ht = stride_h_d - 1
elif ((kernel_h - stride_h_d == 1) or (kernel_h <= stride_h_d)):
    overlap_num = 1
    paddin_ht = kernel_h - 2
elif ((kernel_h - 2 * stride_h_d == 1) or (kernel_h <= 2 * stride_h_d)):
    overlap_num = 2
    paddin_ht = kernel_h - stride_h_d - 2
elif ((kernel_h - 3 * stride_h_d == 1) or (kernel_h <= 3 * stride_h_d)):
    overlap_num = 3
    paddin_ht = kernel_h - 2 * stride_h_d - 2
else:
    overlap_num = 4
    paddin_ht = kernel_h - 3 * stride_h_d - 2

infmap_h_1st = infmap_h
infmap_h = infmap_h + overlap_num
i_addr_inc_1st = infmap_w * (infmap_h_1st - overlap_num)
i_addr_inc = infmap_w * (infmap_h_1st)
oufmap_h_1st = (infmap_h_1st - 1) * stride_h_d + 1 + paddin_ht_1st - kernel_h + 1
oufmap_h = (infmap_h - 1) * stride_h_d + 1 + paddin_ht - kernel_h + 1
oufmap_h_last = (infmap_h - 1) * stride_h_d + 1 + paddin_ht + paddin_hb - kernel_h + 1
o_addr_inc_1st = oufmap_w * oufmap_h_1st * o_precision / 8
o_addr_inc = oufmap_w * oufmap_h * o_precision / 8

if (relu):
    cnn_shift_total = (rscale + 64) + (63) * 2 ** 8 + relu * 2 ** 15
else:
    cnn_shift_total = (rscale + 64) + (rscale + prelu_param + 64) * 2 ** 8 + prelu * 2 ** 15


if (np.mod(kernel_w - paddin_wl,stride_w) == 0):
    if (paddin_wr - np.mod(- infmap_w * stride_w_d,4 * stride_w) >= stride_w):
        master_xw_cnt7 = np.ceil(paddin_wl / stride_w) + int(np.floor((kernel_w - 1 - paddin_wl) / stride_w)) + 1
    else:
        master_xw_cnt7 = 0

w_modify = 0
#paddin_hb_real = (oufmap_h-1)*1+kernel_h-paddin_ht-infmap_h*stride_h_d;
paddin_hb_real = 0
paddin_hb_real_last = paddin_hb

#--------------------------------------------------------------------
def split_deconv_param(funcname = None, filename = None):
    fid1 = open(filename,'w')
    fid1.write('%s:\n' % (funcname))

    fid1.write('//================================================\n' % ())
    fid1.write('//load weight\n' % ())
    fid1.write('//================================================\n' % ())

    fid1.write('ldro r1, r0, #0 \n' % ())   # cnn static para base addr
    fid1.write('mov r6, #0 \n' % ())   # k_n_loop_num_index
    fid1.write('__loop_load_weight:\n' % ())
    fid1.write("rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n")

    fid1.write('//connect ----------------------------------------\n' % ())
    fid1.write('ldro r5, r1, #320 \n' % ())  # data_mem_type：0：sram, 1:flash, 2:psram
    fid1.write('cmp r5, #0 \n')
    fid1.write('beq #4 \n')
    fid1.write('mnts sel=io-ahb,rd=m0p0\n' % ())
    fid1.write('mnts sel=mas0-1,p0-iodat=ioahb\n' % ())
    fid1.write('b #4 \n')
    fid1.write('mnts sel=p-rd0,rd=iord0\n' % ())
    fid1.write('mnts sel=io-rd0,inside=m0p0,outside=prd0\n' % ())
    fid1.write('mnts sel=mas0-1,p0-iodat=iord0\n' % ())

    fid1.write('mnts sel=slv0,din=m0l\n' % ())
    fid1.write('mnts sel=grp4,lmwr=s0_0\n' % ())
    fid1.write('mnts sel=grp5,lmwr=s0_1\n' % ())
    fid1.write('//memory -----------------------------------------\n' % ())
    fid1.write('memc  mode=1,access=1,grp4=1,grp5=1\n' % ())
    fid1.write('//master -----------------------------------------\n' % ())
    # fid1.write('setrl r8, #%d   //C0\n' % (np.mod(np.ceil(infmap_c / 8) * kernel_w * kernel_h * np.ceil(kernel_n / 2) * 2,256)))
    # fid1.write('setrl r9, #%d   //C0\n' % (int(np.floor(np.ceil(infmap_c / 8) * kernel_w * kernel_h * np.ceil(kernel_n / 2) * 2 / 256))))
    fid1.write('ldro r4, r1, #232 \n' % ())  # k_n_loop_num
    fid1.write('sub r4, r6 \n' % ()) 
    fid1.write('cmp r4, #1 \n')
    fid1.write('beq #3 \n')
    fid1.write('ldro r8, r1, #0 \n' % ())
    fid1.write('b #2 \n')
    fid1.write('ldro r8, r1, #4 \n' % ())

    fid1.write('mov r9, r8 \n' % ())
    fid1.write('setrh r8, #0\n' % ())
    fid1.write('lsr r9, #16 \n' % ())

    fid1.write('ares mode=master,sel=select0,chs[0000],sel_row0,cmc[0000],ces[00000000]\n' % ())
    # if (bit4_en):
    #     fid1.write('setrl r10,#4   //SADDR\n' % ())
    # else:
    #     fid1.write('setrl r10,#8   //SADDR\n' % ())
    fid1.write('ldro r2, r1, #324 \n' % ()) # weights_bits
    fid1.write('cmp r2, #4 \n')
    fid1.write('beq #3 \n')
    fid1.write('setrl r10,#8   //SADDR\n' % ())
    fid1.write('b #2 \n')
    fid1.write('setrl r10,#4   //SADDR\n' % ())

    fid1.write('setrl r11,#0   //SADDR\n' % ())
    # fid1.write('setrl r14,#%d   //P0-BASEADDR\n' % (np.mod(kernel_addr,2 ** 16)))
    # fid1.write('setrh r14,#%d                \n' % (int(np.floor(kernel_addr / 2 ** 16))))
    fid1.write('ldro r14, r0, #8 \n' % ())
    fid1.write('ldro r3, r1, #260 \n' % ()) # k_addr_inc
    fid1.write('mul r3, r6 \n' % ())
    fid1.write('add r14, r3 \n' % ())

    fid1.write('ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n' % ())
    # if (bit4_en):
    #     fid1.write('ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over8,eac[0000],cas[00000001]\n' % ())
    fid1.write('cmp r2, #4 \n')
    fid1.write('beq #2 \n')
    fid1.write('b #2 \n')
    fid1.write('ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over8,eac[0000],cas[00000001]\n' % ())

    fid1.write('ares mode=master,sel=select3,sel_data_sour1\n' % ())
    fid1.write('//slave ------------------------------------------\n' % ())
    # fid1.write('setrl r18,#%d     //W[15: 0]\n' % (np.ceil(infmap_c / 8) * kernel_w * kernel_h * np.ceil(kernel_n / 2) * 16))
    fid1.write('cmp r4, #1 \n')
    fid1.write('beq #3 \n')
    fid1.write('ldro r18, r1, #8 \n' % ())
    fid1.write('b #2 \n')
    fid1.write('ldro r18, r1, #12 \n' % ())

    fid1.write('setrh r18,#0      //W[31:16]\n' % ())
    fid1.write('setrl r19,#1      //H[15: 0]\n' % ())
    fid1.write('setrh r19,#0      //H[31:16]\n' % ())
    fid1.write('setrl r20,#1      //C[15: 0]\n' % ())
    fid1.write('setrh r20,#0      //C[31:16]\n' % ())
    fid1.write('setrl r21,#0      //local memory base address\n' % ())
    fid1.write('setrh r21,#0      //pool stride\n' % ())
    fid1.write('dstm0 slave0,mode=normal,precision=0\n' % ())
    fid1.write('dstm0 slave0,inband=64bit,outband=128bit\n' % ())
    fid1.write('//------------------------------------------------\n' % ())
    fid1.write('init start-master0\n' % ())
    fid1.write('wait slave0\n' % ())
    fid1.write('//================================================\n' % ())
    fid1.write('//load feature map\n' % ())
    fid1.write('//================================================\n' % ())
    #------- big_cnn -------
    # fid1.write('mov r0,#1\n' % ())
    # fid1.write('movl r1,#%d\n' % (np.mod(i_addr,2 ** 16)))
    # fid1.write('movh r1,#%d\n' % (int(np.floor(i_addr / 2 ** 16))))
    # fid1.write('movl r2,#%d\n' % (np.mod(i_addr_inc_1st,2 ** 16)))
    # fid1.write('movh r2,#%d\n' % (int(np.floor(i_addr_inc_1st / 2 ** 16))))
    # fid1.write('movl r3,#%d\n' % (np.mod(i_addr_inc,2 ** 16)))
    # fid1.write('movh r3,#%d\n' % (int(np.floor(i_addr_inc / 2 ** 16))))
    # fid1.write('movl r4,#%d\n' % (np.mod(o_addr,2 ** 16)))
    # fid1.write('movh r4,#%d\n' % (int(np.floor(o_addr / 2 ** 16))))
    # fid1.write('movl r5,#%d\n' % (np.mod(o_addr_inc_1st,2 ** 16)))
    # fid1.write('movh r5,#%d\n' % (int(np.floor(o_addr_inc_1st / 2 ** 16))))
    # fid1.write('movl r6,#%d\n' % (np.mod(o_addr_inc,2 ** 16)))
    # fid1.write('movh r6,#%d\n' % (int(np.floor(o_addr_inc / 2 ** 16))))
    # fid1.write('mov r7,#%d\n' % (loop_num))
    fid1.write('mov r7, #0\n')  # in_loop_num_index
    fid1.write('__loop_load_feature:\n' % ())
    fid1.write('rst sel=reset,master0,pecore,regtab1,regtab2,regtab3,router\n' % ())
    #----------------------------------------------------------------------

    fid1.write('//connect ----------------------------------------\n' % ())
    fid1.write('mnts sel=p-rd0,rd=iord0\n' % ())
    fid1.write('mnts sel=io-rd0,inside=m0p0,outside=prd0\n' % ())
    fid1.write('mnts sel=mas0-1,p0-iodat=iord0\n' % ())
    fid1.write('mnts sel=slv0,din=m0l\n' % ())
    fid1.write('mnts sel=grp0,lmwr=s0_0\n' % ())
    fid1.write('mnts sel=grp1,lmwr=s0_1\n' % ())
    fid1.write('mnts sel=grp2,lmwr=s0_2\n' % ())
    fid1.write('mnts sel=grp3,lmwr=s0_3\n' % ())
    fid1.write('//memory -----------------------------------------\n' % ())
    fid1.write('memc  mode=1,access=1,grp0=1,grp1=1,grp2=1,grp3=1\n' % ())
    fid1.write('//master -----------------------------------------\n' % ())
    #------- big_cnn -------
    # fid1.write('setrh r8, #%d   //C2\n' % (np.mod(infmap_h_all,256)))
    # fid1.write('setrh r9, #%d   //C2\n' % (int(np.floor(infmap_h_all / 256))))
    # fid1.write('cmp r0,#%d\n' % (loop_num))
    # fid1.write('beq __input_h_branch0_end\n' % ())
    # fid1.write('setrh r8, #%d   //C2\n' % (np.mod(infmap_h_1st,256)))
    # fid1.write('setrh r9, #%d   //C2\n' % (int(np.floor(infmap_h_1st / 256))))
    # fid1.write('cmp r7,#%d\n' % (loop_num))
    # fid1.write('beq __input_h_branch0_end\n' % ())
    # fid1.write('setrh r8, #%d   //C2\n' % (np.mod(infmap_h,256)))
    # fid1.write('setrh r9, #%d   //C2\n' % (int(np.floor(infmap_h / 256))))
    # fid1.write('__input_h_branch0_end:\n' % ())
    fid1.write('ldro r2, r1, #236 \n' % ())  # in_loop_num
    fid1.write('mov r3, r2 \n') 
    fid1.write('sub r2, r7 \n' % ()) 
    fid1.write('ldro r8, r1, #16 \n' % ())
    fid1.write('ldro r9, r1, #20 \n' % ())
    fid1.write('cmp r3, #1 \n')
    fid1.write('beq __input_h_branch0_end\n' % ())
    fid1.write('ldro r8, r1, #24 \n' % ())
    fid1.write('ldro r9, r1, #28 \n' % ())
    fid1.write('cmp r2, r3 \n')
    fid1.write('beq __input_h_branch0_end\n' % ())
    fid1.write('ldro r8, r1, #40 \n' % ())
    fid1.write('ldro r9, r1, #44 \n' % ())
    fid1.write('__input_h_branch0_end:\n' % ())
    #----------------------------------------------------------------------

    # fid1.write('setrl r8, #%d   //C0\n' % (np.mod(np.ceil(infmap_w / 8),256)))
    # fid1.write('setrl r9, #%d   //C0\n' % (int(np.floor(np.ceil(infmap_w / 8) / 256))))
    fid1.write('ares mode=master,sel=select0,chs[0000],sel_row0,cmc[0000],ces[00000000]\n' % ())
    # fid1.write('setrl r8, #%d   //C4\n' % (np.mod(infmap_c,256)))
    # fid1.write('setrh r8, #%d   //C6\n' % (0))
    # fid1.write('setrl r9, #%d   //C4\n' % (int(np.floor(infmap_c / 256))))
    # fid1.write('setrh r9, #%d   //C6\n' % (0))
    fid1.write('ldro r8, r1, #48 \n' % ())
    fid1.write('mov r9, r8 \n' % ())
    fid1.write('setrh r8, #%d   //C6\n' % (0))
    fid1.write('lsr r9, #16 \n' % ())

    fid1.write('ldro r4, r1, #308 \n' % ()) #infmap_intv
    fid1.write('and r4, #0xFFFF \n' % ())
    fid1.write('cmp r4, #32767 \n' % ())
    fid1.write('ble #2 \n' % ())
    fid1.write('setrl r9, #%d   //C4\n' % (1))

    fid1.write('cmp r4, #16383 \n' % ())
    fid1.write('ble #3 \n' % ())
    fid1.write('ares mode=master,sel=select0,chs[0000],sel_row1,cmc[0000],ces[00001100]\n' % ())
    fid1.write('b #2 \n' % ())
    fid1.write('ares mode=master,sel=select0,chs[0000],sel_row1,cmc[0000],ces[00000000]\n' % ())
    # fid1.write('setrl r10,#8   //SADDR\n' % ())
    # fid1.write('setrh r10,#%d  //SADDR\n' % (np.mod(infmap_w,256)))
    # #------- big_cnn -------
    # #fprintf(fid1,'setrl r11,##d  //SADDR\n',mod(infmap_w*infmap_h,256));
    # fid1.write('setrl r11,#%d  //SADDR\n' % (np.mod(infmap_w * infmap_h_all,256)))
    # #----------------------------------------------------------------------

    # fid1.write('setrh r11,#0   //SADDR\n' % ())
    # fid1.write('setrl r12,#0   //SADDR\n' % ())
    # fid1.write('setrh r12,#%d  //SADDR\n' % (int(np.floor(infmap_w / 256))))
    # #------- big_cnn -------
    # #fprintf(fid1,'setrl r13,##d  //SADDR\n',floor(infmap_w*infmap_h/256));
    # fid1.write('setrl r13,#%d  //SADDR\n' % (int(np.floor(infmap_w * infmap_h_all / 256))))
    # #----------------------------------------------------------------------

    # fid1.write('setrh r13,#0   //SADDR\n' % ())
    fid1.write('ldro r10, r1, #52 \n' % ())
    fid1.write('ldro r12, r1, #56 \n' % ())
    fid1.write('mov r11, r10 \n' % ())
    fid1.write('mov r13, r12 \n' % ())
    fid1.write('lsl r10, #16 \n' % ())
    fid1.write('setrl r10,#8   //SADDR\n' % ())
    fid1.write('lsr r11, #16 \n' % ())  # mod(infmap_intv, 256) * 256
    fid1.write('lsl r12, #16 \n' % ())
    fid1.write('lsr r13, #16 \n' % ())  # floor(infmap_intv/256) * 256

    fid1.write('ldro r5, r1, #308 \n' % ()) #infmap_intv
    fid1.write('cmp r5, #16383 \n' % ())
    fid1.write('ble #10 \n' % ())
    fid1.write('lsr r5, #16 \n' % ())
    # fid1.write('lsl r11, #8 \n' % ())
    fid1.write('add r11, r5 \n' % ())   # mod(infmap_intv,256)*2^8 + floor(infmap_intv/65536));
    fid1.write('mov r13, r4 \n' % ())
    fid1.write('lsr r13, #8 \n' % ())
    fid1.write('lsl r13, #8 \n' % ())
    fid1.write('cmp r4, #32767 \n' % ())
    fid1.write('ble #2 \n' % ())
    fid1.write('add r13, #1 \n' % ())
    fid1.write('setrh r13,#0   //SADDR\n' % ())

    #------- big_cnn -------
    #fprintf(fid1,'setrl r14,##d   //P0-BASEADDR\n',mod(i_addr,2^16));
    #fprintf(fid1,'setrh r14,##d                \n',floor(i_addr/2^16));
    # fid1.write('mov r14,r1\n' % ())
    fid1.write('ldro r14, r0, #4 \n' % ())
    fid1.write('cmp r2, r3\n' % ())
    fid1.write('beq #8 \n' % ())
    fid1.write('ldro r4, r1, #240 \n' % ()) # i_addr_inc_1st
    fid1.write('add r14, r4 \n' % ())
    fid1.write('mov r5, r7 \n' % ())
    fid1.write('sub r5, #1 \n' % ())
    fid1.write('ldro r4, r1, #244 \n' % ()) # i_addr_inc
    fid1.write('mul r5, r4 \n' % ())
    fid1.write('add r14, r5 \n' % ())
    #----------------------------------------------------------------------

    # fid1.write('ldro r4, r1, #308 \n' % ()) #infmap_intv
    # fid1.write('cmp r4, #16383 \n' % ())
    # fid1.write('ble #3 \n' % ())
    # fid1.write('ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over4,eac[0100],cas[00110101]\n' % ())
    # fid1.write('b #2 \n' % ())
    # fid1.write('ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over4,eac[0000],cas[00010101]\n' % ())
    fid1.write('ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over4,eac[0100],cas[00110101]\n' % ())

    fid1.write('ares mode=master,sel=select3,sel_data_sour1\n' % ())
    fid1.write('//slave config -----------------------------------\n' % ())
    # fid1.write('setrl r18,#%d     //W[15: 0]\n' % (infmap_w))
    # fid1.write('setrh r18,#0      //W[31:16]\n' % ())
    fid1.write('ldro r18, r1, #60 \n' % ())

    #------- big_cnn -------
    #fprintf(fid1,'setrl r19,##d     //H[15: 0]\n',infmap_h);

    # fid1.write('setrl r19,#%d     //H[15: 0]\n' % (infmap_h_all))
    # fid1.write('cmp r0,#%d\n' % (loop_num))
    # fid1.write('beq __input_h_branch1_end\n' % ())
    # fid1.write('setrl r19,#%d     //H[15: 0]\n' % (infmap_h_1st))
    # fid1.write('cmp r7,#%d\n' % (loop_num))
    # fid1.write('beq __input_h_branch1_end\n' % ())
    # fid1.write('setrl r19,#%d     //H[15: 0]\n' % (infmap_h))
    fid1.write('ldro r19, r1, #64 \n' % ())
    fid1.write('cmp r3, #1 \n')
    fid1.write('beq __input_h_branch1_end\n' % ())
    fid1.write('ldro r19, r1, #68 \n' % ())
    fid1.write('cmp r2, r3 \n')
    fid1.write('beq __input_h_branch1_end\n' % ())
    fid1.write('ldro r19, r1, #76 \n' % ())
    fid1.write('__input_h_branch1_end:\n' % ())
    #----------------------------------------------------------------------

    fid1.write('setrh r19,#0      //H[31:16]\n' % ())
    # fid1.write('setrl r20,#%d     //C[15: 0]\n' % (infmap_c))
    # fid1.write('setrh r20,#0      //C[31:16]\n' % ())
    fid1.write('ldro r20, r1, #80 \n' % ())
    fid1.write('setrh r20,#0      //C[31:16]\n' % ())

    fid1.write('setrl r21,#0      //local memory base address\n' % ())
    fid1.write('setrh r21,#0x%x%x00 //\n' % (0,0))
    fid1.write('dstm0 slave0,mode=rotate,blk=0,precision=0\n' % ())
    fid1.write('dstm0 slave0,inband=64bit,outband=256bit\n' % ())
    fid1.write('//------------------------------------------------\n' % ())
    fid1.write('init start-master0\n' % ())
    fid1.write('wait slave0\n' % ())
    fid1.write('//================================================\n' % ())
    fid1.write('//Calculation\n' % ())
    fid1.write('//================================================\n' % ())
    fid1.write('//memory ------------------------------------------------\n' % ())
    fid1.write('memc  mode=1,access=1,grp0=1,grp1=1,grp2=1,grp3=1,grp4=1,grp5=1\n' % ())
    fid1.write('//connect -----------------------------------------------\n' % ())
    # if (bias == 0):
    #     fid1.write('mnts sel=mas0-1,p0-lmdat0=grp0,p0-lmdat1=grp1,p0-lmdat2=grp2,p0-lmdat3=grp3\n' % ())
    # else:
    #     fid1.write('mnts sel=p-rd0,rd=iord0\n' % ())
    #     fid1.write('mnts sel=io-rd0,inside=3,outside=prd0\n' % ())
    #     fid1.write('mnts sel=mas0-1,p0-iodat=iord0,p0-lmdat0=grp0,p0-lmdat1=grp1,p0-lmdat2=grp2,p0-lmdat3=grp3\n' % ())
    fid1.write('ldro r4, r1, #312 \n' % ()) # is_bias
    fid1.write('cmp r4, #1 \n')
    fid1.write('beq #6 \n')
    fid1.write('ldro r5, r1, #316 \n' % ()) # is_per_chn
    fid1.write('cmp r5, #1 \n')
    fid1.write('beq #3 \n')
    fid1.write('mnts sel=mas0-1,p0-lmdat0=grp0,p0-lmdat1=grp1,p0-lmdat2=grp2,p0-lmdat3=grp3\n' % ())
    fid1.write('b #10 \n')
    fid1.write('ldro r5, r1, #320 \n' % ())  # data_mem_type：0：sram, 1:flash, 2:psram
    fid1.write('cmp r5, #0 \n')
    fid1.write('beq #4 \n')
    fid1.write('mnts sel=io-ahb,rd=3\n' % ())
    fid1.write('mnts sel=mas0-1,p0-iodat=ioahb,p0-lmdat0=grp0,p0-lmdat1=grp1,p0-lmdat2=grp2,p0-lmdat3=grp3\n' % ())
    fid1.write('b #4 \n')
    fid1.write('mnts sel=p-rd0,rd=iord0\n' % ())
    fid1.write('mnts sel=io-rd0,inside=3,outside=prd0\n' % ())
    fid1.write('mnts sel=mas0-1,p0-iodat=iord0,p0-lmdat0=grp0,p0-lmdat1=grp1,p0-lmdat2=grp2,p0-lmdat3=grp3\n' % ())

    fid1.write('mnts sel=mas0-2,p1-lmdat0=grp4,p1-lmdat1=grp5\n' % ())
    fid1.write('mnts sel=grp0,lmrd=m0p0_0\n' % ())
    fid1.write('mnts sel=grp1,lmrd=m0p0_1\n' % ())
    fid1.write('mnts sel=grp2,lmrd=m0p0_2\n' % ())
    fid1.write('mnts sel=grp3,lmrd=m0p0_3\n' % ())
    fid1.write('mnts sel=grp4,lmrd=m0p1_0\n' % ())
    fid1.write('mnts sel=grp5,lmrd=m0p1_1\n' % ())
    fid1.write('mnts sel=pe,row=m0l,col=m0h\n' % ())
    fid1.write('mnts sel=io-wr,din=pe\n' % ())
    fid1.write('mnts sel=p-wr,wr=iowr\n' % ())
    fid1.write('////master ------------------------------------------------\n' % ())
    # c_map_cnt0 = np.ceil(infmap_c / 8)
    # xc_map_cnt1 = 0
    # kw_map_cnt2 = kernel_w
    # xkw_map_cnt3 = 0
    # kh_map_cnt4 = kernel_h
    # xkh_map_cnt5 = 1
    # w_map_cnt6 = np.ceil(infmap_w * stride_w_d / 4) + w_modify
    # xw_map_cnt7 = master_xw_cnt7
    # #h_map_cnt8  = oufmap_h;
    # xh_map_cnt9 = 16
    # g_map_cnt10 = np.ceil(kernel_n / 2) + 1
    # xg_map_cnt11 = 0
    # # gs_map_cnt12 = ceil(kernel_n/8)+1;
    # # xgs_map_cnt13= 0;

    # c_stride_inf = 1
    # c_stride_ker = 1
    # kw_stride_inf = 0
    # kw_stride_ker = np.ceil(infmap_c / 8)
    # kh_stride_inf = np.ceil(infmap_c / 8) * np.ceil(infmap_w / 4)
    # kh_stride_ker = np.ceil(infmap_c / 8) * kernel_w
    # w_stride_inf = np.ceil(infmap_c / 8)
    # w_stride_ker = 0
    # h_stride_inf = np.ceil(infmap_c / 8) * np.ceil(infmap_w / 4) * stride_h
    # h_stride_ker = 0

    # # g_stride_inf = 0;
    # # g_stride_ker = kernel_w*kernel_h*ceil(infmap_c/8);
    # g_stride_inf = 0
    # g_stride_ker = kernel_w * kernel_h * np.ceil(infmap_c / 8)

    # fid1.write('setrl r8, #%d   //S+T\n' % (np.mod(c_map_cnt0,256) + np.mod(xc_map_cnt1,256) * 256))
    # fid1.write('setrh r8, #%d   //R+W\n' % (np.mod(kh_map_cnt4,256) + np.mod(xkh_map_cnt5,256) * 256))
    # fid1.write('setrl r9, #%d   //S+T\n' % (int(np.floor(c_map_cnt0 / 256)) + 0))
    # fid1.write('setrh r9, #%d   //R+W\n' % (int(np.floor(kh_map_cnt4 / 256)) + 0))
    fid1.write('ldro r8, r1, #84 \n' % ())
    fid1.write('ldro r9, r1, #88 \n' % ())

    fid1.write('ares mode=master,sel=select0,chs[0101],sel_row0,cmc[1010],ces[00000000]\n' % ())
    # fid1.write('setrl r8, #%d   //S+T\n' % (np.mod(kw_map_cnt2,256) + np.mod(xkw_map_cnt3,256) * 256))
    # fid1.write('setrh r8, #%d   //R+W\n' % (np.mod(w_map_cnt6,256) + np.mod(xw_map_cnt7,256) * 256))
    # fid1.write('setrl r9, #%d   //S+T\n' % (int(np.floor(kw_map_cnt2 / 256)) + 0))
    # fid1.write('setrh r9, #%d   //R+W\n' % (int(np.floor(w_map_cnt6 / 256)) + 0))
    fid1.write('ldro r8, r1, #92 \n' % ())
    fid1.write('ldro r9, r1, #96 \n' % ())
    fid1.write('ares mode=master,sel=select0,chs[0101],sel_row1,cmc[1010],ces[01010100]\n' % ())
    #------- big_cnn -------
    # fid1.write('setrl r8, #%d   //S+T\n' % (np.mod(oufmap_h_all,256) + np.mod(xh_map_cnt9,256) * 256))
    # fid1.write('setrl r9, #%d   //S+T\n' % (int(np.floor(oufmap_h_all / 256)) + 0))
    # fid1.write('cmp r0,#%d\n' % (loop_num))
    # fid1.write('beq __output_h_branch0_end\n' % ())
    # fid1.write('setrl r8, #%d   //S+T\n' % (np.mod(oufmap_h_1st,256) + np.mod(xh_map_cnt9,256) * 256))
    # fid1.write('setrl r9, #%d   //S+T\n' % (int(np.floor(oufmap_h_1st / 256)) + 0))
    # fid1.write('cmp r7,#%d\n' % (loop_num))
    # fid1.write('beq __output_h_branch0_end\n' % ())
    # fid1.write('setrl r8, #%d   //S+T\n' % (np.mod(oufmap_h_last,256) + np.mod(xh_map_cnt9,256) * 256))
    # fid1.write('setrl r9, #%d   //S+T\n' % (int(np.floor(oufmap_h_last / 256)) + 0))
    # fid1.write('cmp r7,#1\n' % ())
    # fid1.write('beq __output_h_branch0_end\n' % ())
    # fid1.write('setrl r8, #%d   //S+T\n' % (np.mod(oufmap_h,256) + np.mod(xh_map_cnt9,256) * 256))
    # fid1.write('setrl r9, #%d   //S+T\n' % (int(np.floor(oufmap_h / 256)) + 0))
    
    fid1.write('ldro r4, r1, #232 \n' % ())  # k_loop_num
    fid1.write('sub r4, r6 \n' % ()) 
    fid1.write('cmp r4, #1 \n')
    fid1.write('beq #4 \n')
    fid1.write('ldro r8, r1, #100 \n' % ())
    fid1.write('ldro r9, r1, #104 \n' % ())
    fid1.write('b #3 \n')
    fid1.write('ldro r8, r1, #108 \n' % ())
    fid1.write('ldro r9, r1, #112 \n' % ())
    
    # tmp for g_map_cnt10 and g_map_cnt10_last
    fid1.write('ldro r10, r1, #100 \n' % ())
    fid1.write('ldro r11, r1, #104 \n' % ())
    fid1.write('cmp r3, #1 \n')
    fid1.write('beq __output_h_branch0_end\n' % ())
    fid1.write('ldro r10, r1, #116 \n' % ())
    fid1.write('ldro r11, r1, #120 \n' % ())
    fid1.write('cmp r2, r3 \n')
    fid1.write('beq __output_h_branch0_end\n' % ())
    fid1.write('ldro r10, r1, #124 \n' % ())
    fid1.write('ldro r11, r1, #128 \n' % ())
    fid1.write('cmp r2, #1\n' % ())
    fid1.write('beq __output_h_branch0_end\n' % ())
    fid1.write('ldro r10, r1, #108 \n' % ())
    fid1.write('ldro r11, r1, #112 \n' % ())
    fid1.write('__output_h_branch0_end:\n' % ())

    fid1.write('setrl r8, #0 \n' % ())
    fid1.write('setrl r9, #0 \n' % ())
    fid1.write('setrh r10, #0 \n' % ())
    fid1.write('setrh r11, #0 \n' % ())
    fid1.write('orr r8, r10 \n' % ())
    fid1.write('orr r9, r11 \n' % ())
    #-------------------------------------------------------------------------------------------

    # fid1.write('setrh r8, #%d   //R+W\n' % (np.mod(g_map_cnt10,256) + np.mod(xg_map_cnt11,256) * 256))
    # fid1.write('setrh r9, #%d   //R+W\n' % (int(np.floor(g_map_cnt10 / 256)) + 0))
    fid1.write('ares mode=master,sel=select0,chs[0101],sel_row2,cmc[1010],ces[01010100]\n' % ())
    fid1.write('ares mode=master,sel=select1,sel_hold,or,en_from_sour1,sel_en_line1,elf[0000],efcs[10101010]\n' % ())
    fid1.write('ares mode=master,sel=select1,sel_hold,or,en_from_sour1,sel_en_line3,elf[0000],efcs[10101010]\n' % ())
    #### infmap P0 address #####
    # fid1.write('setrl r10,#%d     \n' % (np.mod(c_stride_inf,256)))
    # fid1.write('setrh r10,#%d     \n' % (np.mod(kh_stride_inf,256)))
    # fid1.write('setrl r11,#%d     \n' % (np.mod(kw_stride_inf,256)))
    # fid1.write('setrh r11,#%d     \n' % (np.mod(w_stride_inf,256)))
    # fid1.write('setrl r12,#%d     \n' % (int(np.floor(c_stride_inf / 256))))
    # fid1.write('setrh r12,#%d     \n' % (int(np.floor(kh_stride_inf / 256))))
    # fid1.write('setrl r13,#%d     \n' % (int(np.floor(kw_stride_inf / 256))))
    # fid1.write('setrh r13,#%d     \n' % (int(np.floor(w_stride_inf / 256))))
    fid1.write('ldro r10, r1, #132 \n' % ())
    fid1.write('ldro r11, r1, #136 \n' % ())
    fid1.write('ldro r12, r1, #140 \n' % ())
    fid1.write('ldro r13, r1, #144 \n' % ())

    fid1.write('ldro r14, r1, #332 \n' % ())
    fid1.write('cmp r3, #1 \n')
    fid1.write('beq __output_h_branch3_end\n' % ())
    fid1.write('ldro r14, r1, #332 \n' % ())
    fid1.write('cmp r2, r3\n')
    fid1.write('beq __output_h_branch3_end\n' % ())
    fid1.write('ldro r14, r1, #148 \n' % ())
    fid1.write('cmp r2, #1\n' % ())
    fid1.write('beq __output_h_branch3_end\n' % ())
    fid1.write('ldro r14, r1, #148 \n' % ())
    fid1.write('__output_h_branch3_end:\n' % ())

    # fid1.write('setrl r14,#0   //P0-BASEADDR\n' % ())
    # fid1.write('setrh r14,#0                \n' % ())
    fid1.write('ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over10,eac[0000],cas[01010101]\n' % ())
    # fid1.write('setrl r10,#%d     \n' % (np.mod(h_stride_inf,256)))
    # fid1.write('setrh r10,#%d     \n' % (np.mod(g_stride_inf,256)))
    # fid1.write('setrl r12,#%d     \n' % (int(np.floor(h_stride_inf / 256))))
    # fid1.write('setrh r12,#%d     \n' % (int(np.floor(g_stride_inf / 256))))
    fid1.write('ldro r10, r1, #152 \n' % ())
    # fid1.write('ldro r11, r1, #156 \n' % ())
    fid1.write('ldro r12, r1, #160 \n' % ())
    # fid1.write('ldro r13, r1, #164 \n' % ())

    fid1.write('ares mode=master,sel=select2,sel_port0,sel_high8,sel_master_over10,eac[0000],cas[00000101]\n' % ())
    #### infmap P1 address ####
    # fid1.write('setrl r10,#%d     \n' % (np.mod(c_stride_ker,256)))
    # fid1.write('setrh r10,#%d     \n' % (np.mod(kh_stride_ker,256)))
    # fid1.write('setrl r11,#%d     \n' % (np.mod(kw_stride_ker,256)))
    # fid1.write('setrh r11,#%d     \n' % (np.mod(w_stride_ker,256)))
    # fid1.write('setrl r12,#%d     \n' % (int(np.floor(c_stride_ker / 256))))
    # fid1.write('setrh r12,#%d     \n' % (int(np.floor(kh_stride_ker / 256))))
    # fid1.write('setrl r13,#%d     \n' % (int(np.floor(kw_stride_ker / 256))))
    # fid1.write('setrh r13,#%d     \n' % (int(np.floor(w_stride_ker / 256))))
    fid1.write('ldro r10, r1, #168 \n' % ())
    fid1.write('ldro r11, r1, #172 \n' % ())
    fid1.write('ldro r12, r1, #176 \n' % ())
    fid1.write('ldro r13, r1, #180 \n' % ())
    fid1.write('ldro r14, r1, #184 \n' % ())
    fid1.write('ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[01010101]\n' % ())
    # fid1.write('setrl r10,#%d     \n' % (np.mod(h_stride_ker,256)))
    # fid1.write('setrh r10,#%d     \n' % (np.mod(g_stride_ker,256)))
    # fid1.write('setrl r12,#%d     \n' % (int(np.floor(h_stride_ker / 256))))
    # fid1.write('setrh r12,#%d     \n' % (int(np.floor(g_stride_ker / 256))))
    fid1.write('ldro r10, r1, #188 \n' % ())
    # fid1.write('ldro r11, r1, #192 \n' % ())
    fid1.write('ldro r12, r1, #196 \n' % ())
    # fid1.write('ldro r13, r1, #200 \n' % ())
	
    fid1.write('ldro r17, r1, #204 \n' % ())
	
	#------- big_cnn -------
    #fprintf(fid1,'setrh r17,##d                \n',(kernel_h-paddin_hb_real-1)*2^3+paddin_ht+8*2^6);

    # fid1.write('setrh r17,#%d                \n' % ((kernel_h - paddin_hb_real_last - 1) * 2 ** 3 + paddin_ht_1st + 8 * 2 ** 6))
    # fid1.write('cmp r0,#%d\n' % (loop_num))
    # fid1.write('beq __output_h_branch1_end\n' % ())
    # fid1.write('setrh r17,#%d                \n' % ((kernel_h - paddin_hb_real - 1) * 2 ** 3 + paddin_ht_1st + 8 * 2 ** 6))
    # fid1.write('cmp r7,#%d\n' % (loop_num))
    # fid1.write('beq __output_h_branch1_end\n' % ())
    # fid1.write('setrh r17,#%d                \n' % ((kernel_h - paddin_hb_real_last - 1) * 2 ** 3 + paddin_ht + 8 * 2 ** 6))
    # fid1.write('cmp r7,#1\n' % ())
    # fid1.write('beq __output_h_branch1_end\n' % ())
    # fid1.write('setrh r17,#%d                \n' % ((kernel_h - paddin_hb_real - 1) * 2 ** 3 + paddin_ht + 8 * 2 ** 6))
    fid1.write('ldro r18, r1, #208 \n' % ())
    fid1.write('cmp r3, #1 \n')
    fid1.write('beq __output_h_branch1_end\n' % ())
    fid1.write('ldro r18, r1, #212 \n' % ())
    fid1.write('cmp r2, r3\n')
    fid1.write('beq __output_h_branch1_end\n' % ())
    fid1.write('ldro r18, r1, #216 \n' % ())
    fid1.write('cmp r2, #1\n' % ())
    fid1.write('beq __output_h_branch1_end\n' % ())
    fid1.write('ldro r18, r1, #220 \n' % ())
    fid1.write('__output_h_branch1_end:\n' % ())
    #------------------------------------------------------------------------------------------------

    fid1.write('ares mode=master,sel=select2,sel_port1,sel_high8,sel_master_over4,eac[0000],cas[00000101]\n' % ())
    fid1.write('setrl r15,#%d                \n' % (0 * 16 + 2 * 4 + 1))
    fid1.write('ares mode=master,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour5,sel_dp0,dcl2\n' % ())
    fid1.write('setrh r16,#0x0%d03            \n' % (3))

    fid1.write('ares mode=master,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour5,sel_dp0,dcl2\n' % ())
    fid1.write('setrl r16,#0x0000            \n' % ())

    #fprintf(fid1,'setrl r15,##d                \n',0);
    #fprintf(fid1,'setrl r16,#0x0004            \n');# S rshift 64bit
    fid1.write('ares mode=master,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour5,sel_dp1,dcl1\n' % ())
    # fid1.write('setrl r17,#%d                \n' % (4 + kernel_w * 2 ** 3 + log2(stride_w_d) * 2 ** 6 + log2(stride_h_d) * 2 ** 8 + paddin_wl * 2 ** 10 + bias * 2 ** 13))


    # fid1.write('setrl r14,#%d   //P0-BASEADDR\n' % (np.mod(bias_addr,2 ** 16)))
    # fid1.write('setrh r14,#%d                \n' % (int(np.floor(bias_addr / 2 ** 16))))
    fid1.write('ldro r14, r0, #12 \n' % ())
    fid1.write('ldro r4, r1, #264 \n' % ()) # b_addr_inc
    fid1.write('mul r4, r6 \n' % ())
    fid1.write('add r14, r4 \n' % ())

    fid1.write('//------------------ pe config -------------------------\n' % ())
    # fid1.write('setrh r23, #%d      // SHIFT\n' % (cnn_shift_total))
    # fid1.write('setrl r22, #0x%x%x%x%x\n' % (ow_msk,ow_1st_msk,ow_last_num,ow_first_num))
    # fid1.write('setrh r22, #0x%x\n' % (ow_num))
    fid1.write('ldro r8, r1, #228 \n' % ()) #relux_val
    fid1.write('ldro r23, r1, #268 \n' % ())
    fid1.write('ldro r22, r1, #272 \n' % ())

    fid1.write('setrl r24, #0  // MMAC0\n' % ())
    fid1.write('setrh r24, #0  // MMAC0\n' % ())
    fid1.write('setrl r25, #0          \n' % ())
    fid1.write('setrh r25, #0          \n' % ())
    # fid1.write('setrl r26, #0x4053\n' % ())
    # fid1.write('setrh r26, #0x00%x2\n' % (log2(o_precision) - 3))
    # fid1.write('setrl r27, #%d    // integr length\n' % (np.mod(np.ceil(infmap_c / 8) * kernel_h - 1,2 ** 16)))
    # fid1.write('setrh r27, #%d    // integr length\n' % (int(np.floor((np.ceil(infmap_c / 8) * kernel_h - 1) / 2 ** 16))))
    # fid1.write('dprc  intgnet=l3,intgnet-mode=1,comshift=0,outlayer=l6,outlayer-mode=%d\n' % (5 - log2(o_precision)))
    fid1.write('ldro r27, r1, #276 \n' % ())
    fid1.write('setrl r26, #0x4053\n' % ())
    fid1.write('ldro r4, r1, #328 \n' % ())    # ou_bits
    fid1.write('cmp r4, #32 \n')
    fid1.write('beq #4 \n')
    fid1.write('setrh r26, #0x0802\n')
    fid1.write('dprc  intgnet=l3,intgnet-mode=1,comshift=0,outlayer=l6,outlayer-mode=2\n')
    fid1.write('b #3 \n')
    fid1.write('setrh r26, #0x0822\n')
    fid1.write('dprc  intgnet=l3,intgnet-mode=1,comshift=0,outlayer=l6,outlayer-mode=0\n')

    fid1.write('//---------------- iow config -----------------\n' % ())
    #------- big_cnn -------
    #fprintf(fid1,'setrl r20,##d    //address low  16bit\n',mod(o_addr,2^16));
    #fprintf(fid1,'setrh r20,##d    //address high 16bit\n',floor(o_addr/2^16));
    #fprintf(fid1,'setrl r18,##d    //channel length low  16bit\n', mod(oufmap_w*oufmap_h*o_precision/8,2^16));
    #fprintf(fid1,'setrh r18,##d    //channel length high 16bit\n',floor(oufmap_w*oufmap_h*o_precision/8/2^16));
    #fprintf(fid1,'setrl r19,##d    //channel number\n',kernel_n);
    #fprintf(fid1,'setrl r21,##d    //interval low  16bit\n'  ,mod(oufmap_w*oufmap_h*o_precision/8,2^16));
    #fprintf(fid1,'setrh r21,##d    //interval high 16bit\n',floor(oufmap_w*oufmap_h*o_precision/8/2^16));
    fid1.write('ldro r20, r0, #16 \n' % ())
    fid1.write('ldro r4, r1, #256 \n' % ()) # k_o_addr_inc
    fid1.write('mul r4, r6 \n' % ())
    fid1.write('add r20, r4 \n' % ())
    fid1.write('cmp r2, r3\n' % ())
    fid1.write('beq #8 \n' % ())
    fid1.write('ldro r4, r1, #248 \n' % ()) # o_addr_inc_1st
    fid1.write('add r20, r4 \n' % ())
    fid1.write('mov r5, r7 \n' % ())
    fid1.write('sub r5, #1 \n' % ())
    fid1.write('ldro r4, r1, #252 \n' % ()) # o_addr_inc
    fid1.write('mul r5, r4 \n' % ())
    fid1.write('add r20, r5 \n' % ())


    # fid1.write('setrl r18,#%d    //channel length low  16bit\n' % (np.mod(oufmap_w * oufmap_h_all * o_precision / 8,2 ** 16)))
    # fid1.write('setrh r18,#%d    //channel length high 16bit\n' % (int(np.floor(oufmap_w * oufmap_h_all * o_precision / 8 / 2 ** 16))))
    # fid1.write('cmp r0,#%d\n' % (loop_num))
    # fid1.write('beq __output_h_branch2_end\n' % ())
    # fid1.write('setrl r18,#%d    //channel length low  16bit\n' % (np.mod(oufmap_w * oufmap_h_1st * o_precision / 8,2 ** 16)))
    # fid1.write('setrh r18,#%d    //channel length high 16bit\n' % (int(np.floor(oufmap_w * oufmap_h_1st * o_precision / 8 / 2 ** 16))))
    # fid1.write('cmp r7,#%d\n' % (loop_num))
    # fid1.write('beq __output_h_branch2_end\n' % ())
    # fid1.write('setrl r18,#%d    //channel length low  16bit\n' % (np.mod(oufmap_w * oufmap_h_last * o_precision / 8,2 ** 16)))
    # fid1.write('setrh r18,#%d    //channel length high 16bit\n' % (int(np.floor(oufmap_w * oufmap_h_last * o_precision / 8 / 2 ** 16))))
    # fid1.write('cmp r7,#1\n' % ())
    # fid1.write('beq __output_h_branch2_end\n' % ())
    # fid1.write('setrl r18,#%d    //channel length low  16bit\n' % (np.mod(oufmap_w * oufmap_h * o_precision / 8,2 ** 16)))
    # fid1.write('setrh r18,#%d    //channel length high 16bit\n' % (int(np.floor(oufmap_w * oufmap_h * o_precision / 8 / 2 ** 16))))
    fid1.write('ldro r18, r1, #280 \n' % ())
    fid1.write('cmp r3, #1 \n')
    fid1.write('beq __output_h_branch2_end\n' % ())
    fid1.write('ldro r18, r1, #284 \n' % ())
    fid1.write('cmp r2, r3\n')
    fid1.write('beq __output_h_branch2_end\n' % ())
    fid1.write('ldro r18, r1, #288 \n' % ())
    fid1.write('cmp r2, #1\n' % ())
    fid1.write('beq __output_h_branch2_end\n' % ())
    fid1.write('ldro r18, r1, #292 \n' % ())
    fid1.write('__output_h_branch2_end:\n' % ())

    # fid1.write('setrl r19,#%d    //channel number\n' % (kernel_n))
    # fid1.write('setrl r21,#%d    //interval low  16bit\n' % (np.mod(oufmap_w * oufmap_h_all * o_precision / 8,2 ** 16)))
    # fid1.write('setrh r21,#%d    //interval high 16bit\n' % (int(np.floor(oufmap_w * oufmap_h_all * o_precision / 8 / 2 ** 16))))
    fid1.write('ldro r4, r1, #232 \n' % ())  # k_loop_num
    fid1.write('sub r4, r6 \n' % ()) 
    fid1.write('cmp r4, #1 \n')
    fid1.write('beq #3 \n')
    fid1.write('ldro r19, r1, #296 \n' % ())
    fid1.write('b #2 \n')
    fid1.write('ldro r19, r1, #300 \n' % ())
    fid1.write('ldro r21, r1, #304 \n' % ())
    #--------------------------------------------------------------------------------------------------------

    # fid1.write('iow bw=%dbit,ch3=0,ch2=0,ch1=1,ch0=1\n' % (o_precision * 4))
    fid1.write('ldro r4, r1, #328 \n' % ())    # ou_bits
    fid1.write('cmp r4, #32 \n')
    fid1.write('beq #3 \n')
    fid1.write('iow bw=32bit,ch3=0,ch2=0,ch1=1,ch0=1\n')
    fid1.write('b #2 \n')
    fid1.write('iow bw=128bit,ch3=0,ch2=0,ch1=1,ch0=1\n')

    fid1.write('init start-master0\n' % ())
    fid1.write('wait iow\n' % ())
    #------- big_cnn -------
    fid1.write('ldro r4, r1, #236 \n' % ()) # in_loop_num
    fid1.write('add r7, #1\n' % ())
    fid1.write('cmp r7, r4 \n')
    fid1.write('bne __loop_load_feature\n' % ())
    #----------------------------------------
    fid1.write('ldro r5, r1, #232 \n' % ()) # k_n_loop_num
    fid1.write('add r6, #1\n' % ())
    fid1.write('cmp r6, r5\n' % ())
    fid1.write('bne __loop_load_weight\n' % ())
    #----------------------------------------

    fid1.write('mov r0, #0\n')
    fid1.write('bl lr\n')
    fid1.close()

if __name__ == "__main__":
    split_deconv_param("luna_api_split_deconv", "split_deconv.s")
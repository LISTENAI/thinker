import math
import os

def body_detection_layer123_new():
    layer_keys = ['op','iw','ih','ic','sw','sh','kw','kh','kn','pl','pr','pt','pb','k4bit','bias','shift','rscale','relu','prelu','prelu_param','relux','relux_param']
    
    loop_num = 15
    
    layer0_param = [8,320,240,3,2,2,3,3,16,1,1,1,0,0,1,0,7,1,0,0,0,0]
    layer1_param = [8,160,120,16,1,1,3,3,16,1,1,1,1,0,1,0,7,1,0,0,0,0]
    layer2_param = [8,160,120,16,2,2,3,3,32,1,1,1,0,0,1,0,6,1,0,0,0,0]
    
    i_addr = 0
    o_addr = 0
    o_addr_0 = 200000
    w_addr = 0
    b_addr = 0
    
    oufmap_h_all = 60
    oufmap_w_api1 = 160
    oufmap_w_api2 = 160
    oufmap_w_api3 = 80
    bit4_en = 0
    
    ahb_en = 1  # means if the feature/kernel/bias are in psram
    
    l0 = dict(zip(layer_keys, layer0_param))
    l1 = dict(zip(layer_keys, layer1_param))
    l2 = dict(zip(layer_keys, layer2_param))
    
    infmap_w_api1 = l0['iw']
    infmap_h = l0['ih']
    infmap_c_api1 = l0['ic']
    
    stride_w_api1 = l0['sw']
    stride_h_api1 = l0['sh']
    
    kernel_w_api1 = l0['kw']
    kernel_h_api1 = l0['kh']
    kernel_n_api1 = l0['kn']
    
    paddin_wl_api1 = l0['pl']
    paddin_ht_api1 = l0['pt']
    paddin_hb_api1 = l0['pb']
    
    rscale_api1 = l0['rscale']
    relu_api1 = l0['relu']
    prelu_param_api1 = l0['prelu_param']
    prelu_api1 = l0['prelu']
    relux_param_api1 = l0['relux_param']
    relux_api1 = l0['relux']
    
    bias_api1 = l0['bias']
    shift_per_ch_en_api1 = l0['shift']
    bias_in_flash_api1 = ahb_en
    ahb_en_api1 = ahb_en
    
    i_addr_api1 = i_addr
    kernel_addr_api1 = w_addr  # layer0{2} in Matlab
    bias_addr_api1 = b_addr    # layer0{5} in Matlab
    o_addr_api1 = o_addr_0
    o_precision_api1 = l0['op']
    
    infmap_w_api2 = l1['iw']
    infmap_c_api2 = l1['ic']
    
    stride_w_api2 = l1['sw']
    stride_h_api2 = l1['sh']
    
    kernel_w_api2 = l1['kw']
    kernel_h_api2 = l1['kh']
    kernel_n_api2 = l1['kn']
    
    paddin_wl_api2 = l1['pl']
    paddin_ht_api2 = l1['pt']
    paddin_hb_api2 = l1['pb']
    
    rscale_api2 = l1['rscale']
    relu_api2 = l1['relu']
    prelu_param_api2 = l1['prelu_param']
    prelu_api2 = l1['prelu']
    relux_param_api2 = l1['relux_param']
    relux_api2 = l1['relux']
    
    bias_api2 = l1['bias']
    shift_per_ch_en_api2 = l1['shift']
    bias_in_flash_api2 = ahb_en
    ahb_en_api2 = 0
    
    i_addr_api2 = o_addr_0
    kernel_addr_api2 = w_addr + math.ceil(infmap_c_api1/8) * kernel_w_api1 * kernel_h_api1 * math.ceil(kernel_n_api1/4)
    bias_addr_api2 = b_addr + kernel_n_api1 * 4
    o_addr_api2 = o_addr_0
    o_precision_api2 = l1['op']
    
    infmap_w_api3 = l2['iw']
    infmap_c_api3 = l2['ic']
    
    stride_w_api3 = l2['sw']
    stride_h_api3 = l2['sh']
    
    kernel_w_api3 = l2['kw']
    kernel_h_api3 = l2['kh']
    kernel_n_api3 = l2['kn']
    
    paddin_wl_api3 = l2['pl']
    paddin_ht_api3 = l2['pt']
    paddin_hb_api3 = l2['pb']
    
    rscale_api3 = l2['rscale']
    relu_api3 = l2['relu']
    prelu_param_api3 = l2['prelu_param']
    prelu_api3 = l2['prelu']
    relux_param_api3 = l2['relux_param']
    relux_api3 = l2['relux']
    
    bias_api3 = l2['bias']
    shift_per_ch_en_api3 = l2['shift']
    bias_in_flash_api3 = ahb_en
    ahb_en_api3 = 0
    
    i_addr_api3 = o_addr_0
    kernel_addr_api3 = w_addr + math.ceil(infmap_c_api1/8) * kernel_w_api1 * kernel_h_api1 * math.ceil(kernel_n_api1/4) + math.ceil(infmap_c_api2/8) * kernel_w_api2 * kernel_h_api2 * math.ceil(kernel_n_api2/4)
    bias_addr_api3 = b_addr + (kernel_n_api1 + kernel_n_api2) * 4
    o_addr_api3 = o_addr
    o_precision_api3 = l2['op']
    
    # Note: loop_num is already defined above
    
    kernel_oaddr_api2_incr = math.ceil(infmap_c_api1/8) * kernel_w_api1 * kernel_h_api1 * math.ceil(kernel_n_api1/4)
    kernel_oaddr_api3_incr = kernel_oaddr_api2_incr + math.ceil(infmap_c_api2/8) * kernel_w_api2 * kernel_h_api2 * math.ceil(kernel_n_api2/4)
    
    api1_overlap = kernel_h_api1 - stride_h_api1
    api2_overlap = kernel_h_api2 - stride_h_api2
    api3_overlap = kernel_h_api3 - stride_h_api3
    
    total_overlap = (api3_overlap * stride_h_api2 + api2_overlap) * stride_h_api1 + api1_overlap
    
    kernel_oaddr_api2_incr = math.ceil(infmap_c_api1/8) * kernel_w_api1 * kernel_h_api1 * math.ceil(kernel_n_api1/4)
    kernel_oaddr_api3_incr = kernel_oaddr_api2_incr + math.ceil(infmap_c_api2/8) * kernel_w_api2 * kernel_h_api2 * math.ceil(kernel_n_api2/4)
    
    # every block
    oufmap_h_api3 = oufmap_h_all / loop_num  # only for api123
    infmap_h_1st_api3 = oufmap_h_api3 * stride_h_api3 + kernel_h_api3 - stride_h_api3 - paddin_ht_api3
    infmap_h_1st_api2 = (oufmap_h_api3 * stride_h_api3 + kernel_h_api3 - stride_h_api3 - paddin_ht_api3) * stride_h_api2 + kernel_h_api2 - stride_h_api2 - paddin_ht_api2
    infmap_h_1st_api1 = ((oufmap_h_api3 * stride_h_api3 + kernel_h_api3 - stride_h_api3 - paddin_ht_api3) * stride_h_api2 + kernel_h_api2 - stride_h_api2 - paddin_ht_api2) * stride_h_api1 + kernel_h_api1 - stride_h_api1 - paddin_ht_api1
    
    infmap_h_api3 = oufmap_h_api3 * stride_h_api3 + kernel_h_api3 - stride_h_api3
    infmap_h_api2 = (oufmap_h_api3 * stride_h_api3 + kernel_h_api3 - stride_h_api3) * stride_h_api2 + kernel_h_api2 - stride_h_api2
    infmap_h_api1 = ((oufmap_h_api3 * stride_h_api3 + kernel_h_api3 - stride_h_api3) * stride_h_api2 + kernel_h_api2 - stride_h_api2) * stride_h_api1 + kernel_h_api1 - stride_h_api1
    
    infmap_h_last_api3 = oufmap_h_api3 * stride_h_api3 + kernel_h_api3 - stride_h_api3 - paddin_hb_api3
    infmap_h_last_api2 = (oufmap_h_api3 * stride_h_api3 + kernel_h_api3 - stride_h_api3 - paddin_hb_api3) * stride_h_api2 + kernel_h_api2 - stride_h_api2 - paddin_hb_api2
    infmap_h_last_api1 = ((oufmap_h_api3 * stride_h_api3 + kernel_h_api3 - stride_h_api3 - paddin_hb_api3) * stride_h_api2 + kernel_h_api2 - stride_h_api2 - paddin_hb_api2) * stride_h_api1 + kernel_h_api1 - stride_h_api1 - paddin_hb_api1
    
    i_addr_inc_1st_api1 = infmap_w_api1 * (infmap_h_1st_api1 - total_overlap)
    i_addr_inc_api1 = infmap_w_api1 * (infmap_h_api1 - total_overlap)
    
    oufmap_h_1st_api2 = (infmap_h_1st_api2 + paddin_ht_api2 - kernel_h_api2 + stride_h_api2) / stride_h_api2
    oufmap_h_api2 = (infmap_h_api2 - kernel_h_api2 + stride_h_api2) / stride_h_api2
    oufmap_h_last_api2 = (infmap_h_last_api2 + paddin_hb_api2 - kernel_h_api2 + stride_h_api2) / stride_h_api2
    oufmap_h_1st_api1 = (infmap_h_1st_api1 + paddin_ht_api1 - kernel_h_api1 + stride_h_api1) / stride_h_api1
    oufmap_h_api1 = (infmap_h_api1 - kernel_h_api1 + stride_h_api1) / stride_h_api1
    oufmap_h_last_api1 = (infmap_h_last_api1 + paddin_hb_api1 - kernel_h_api1 + stride_h_api1) / stride_h_api1
    o_addr_inc_api3 = oufmap_w_api3 * oufmap_h_api3 * o_precision_api3 / 8
    
    # api1 pe_core config
    if relu_api1:
        cnn_shift_total_api1 = (rscale_api1 + 64) + (63) * 2**8 + relu_api1 * 2**15
    else:
        cnn_shift_total_api1 = (rscale_api1 + 64) + (rscale_api1 + prelu_param_api1 + 64) * 2**8 + prelu_api1 * 2**15
    
    mask_case_api1 = math.ceil((paddin_wl_api1 % (8 * stride_w_api1)) / stride_w_api1) % 8
    
    ow_1st_num_api1 = mask_case_api1 + 1
    if oufmap_w_api1 < ow_1st_num_api1:
        ow_first_num_api1 = oufmap_w_api1
        ow_1st_msk_api1 = 2**8 - 2**(8 - ow_1st_num_api1) - (2**(ow_1st_num_api1 - oufmap_w_api1) - 1) * 2**(8 - (ow_1st_num_api1 - oufmap_w_api1))
    else:
        ow_first_num_api1 = ow_1st_num_api1
        ow_1st_msk_api1 = 2**8 - 2**(8 - ow_1st_num_api1)
    
    ow_minus_1st_api1 = oufmap_w_api1 - ow_first_num_api1
    
    if ow_minus_1st_api1 % 8 == 0:
        if ow_minus_1st_api1 == 0:
            ow_last_num_api1 = 0
        else:
            ow_last_num_api1 = 8
    else:
        ow_last_num_api1 = ow_minus_1st_api1 % 8
    ow_last_msk_api1 = 2**ow_last_num_api1 - 1
    
    ow_num_api1 = math.ceil(ow_minus_1st_api1 / 8)
    
    # api2 pe_core config
    if relu_api2:
        cnn_shift_total_api2 = (rscale_api2 + 64) + (63) * 2**8 + relu_api2 * 2**15
    else:
        cnn_shift_total_api2 = (rscale_api2 + 64) + (rscale_api2 + prelu_param_api2 + 64) * 2**8 + prelu_api2 * 2**15
    
    mask_case_api2 = math.ceil((paddin_wl_api2 % (8 * stride_w_api2)) / stride_w_api2) % 8
    
    ow_1st_num_api2 = mask_case_api2 + 1
    if oufmap_w_api2 < ow_1st_num_api2:
        ow_first_num_api2 = oufmap_w_api2
        ow_1st_msk_api2 = 2**8 - 2**(8 - ow_1st_num_api2) - (2**(ow_1st_num_api2 - oufmap_w_api2) - 1) * 2**(8 - (ow_1st_num_api2 - oufmap_w_api2))
    else:
        ow_first_num_api2 = ow_1st_num_api2
        ow_1st_msk_api2 = 2**8 - 2**(8 - ow_1st_num_api2)
    
    ow_minus_1st_api2 = oufmap_w_api2 - ow_first_num_api2
    
    if ow_minus_1st_api2 % 8 == 0:
        if ow_minus_1st_api2 == 0:
            ow_last_num_api2 = 0
        else:
            ow_last_num_api2 = 8
    else:
        ow_last_num_api2 = ow_minus_1st_api2 % 8
    ow_last_msk_api2 = 2**ow_last_num_api2 - 1
    
    ow_num_api2 = math.ceil(ow_minus_1st_api2 / 8)
    
    # api3 pe_core config
    if relu_api3:
        cnn_shift_total_api3 = (rscale_api3 + 64) + (63) * 2**8 + relu_api3 * 2**15
    else:
        cnn_shift_total_api3 = (rscale_api3 + 64) + (rscale_api3 + prelu_param_api3 + 64) * 2**8 + prelu_api3 * 2**15
    
    mask_case_api3 = math.ceil((paddin_wl_api3 % (8 * stride_w_api3)) / stride_w_api3) % 8
    
    ow_1st_num_api3 = mask_case_api3 + 1
    if oufmap_w_api3 < ow_1st_num_api3:
        ow_first_num_api3 = oufmap_w_api3
        ow_1st_msk_api3 = 2**8 - 2**(8 - ow_1st_num_api3) - (2**(ow_1st_num_api3 - oufmap_w_api3) - 1) * 2**(8 - (ow_1st_num_api3 - oufmap_w_api3))
    else:
        ow_first_num_api3 = ow_1st_num_api3
        ow_1st_msk_api3 = 2**8 - 2**(8 - ow_1st_num_api3)
    
    ow_minus_1st_api3 = oufmap_w_api3 - ow_first_num_api3
    
    if ow_minus_1st_api3 % 8 == 0:
        if ow_minus_1st_api3 == 0:
            ow_last_num_api3 = 0
        else:
            ow_last_num_api3 = 8
    else:
        ow_last_num_api3 = ow_minus_1st_api3 % 8
    ow_last_msk_api3 = 2**ow_last_num_api3 - 1
    
    ow_num_api3 = math.ceil(ow_minus_1st_api3 / 8)
    
    # Create output directory if it doesn't exist
    # os.makedirs('../../assembler', exist_ok=True)
    
    with open('./test.s', 'w') as fid1:
        # ==================== API1 Weight Loading ====================
        fid1.write('//================================================\n')
        fid1.write('//load api1 weight\n')
        fid1.write('//================================================\n')
        fid1.write('//connect ----------------------------------------\n')
        if ahb_en:
            fid1.write('mnts sel=slv,din=bs\n')
        else:
            fid1.write('mnts sel=iord,ch0=m1\n')
            fid1.write('mnts sel=mas1,p0=iord0\n')
            fid1.write('mnts sel=slv,din=m1\n')
        fid1.write('mnts sel=mem,wr=on\n')
        fid1.write('//master1 -----------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        # fid1.write(f'setr  r8, #{kernel_addr_api1}\n')
        fid1.write(f'ldro r8, r0, #8\n')
        fid1.write('setrl r13, #1\n')
        fid1.write('setrh r13, #1\n')
        if ahb_en:
            if bit4_en:
                fid1.write(f'setrl r12, #{int(16 * math.ceil(infmap_c_api1/8) * kernel_w_api1 * kernel_h_api1 * math.ceil(kernel_n_api1/4))}\n')
                fid1.write('ares mode=busrd,cfg=0,extend=1,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n')
            else:
                fid1.write(f'setrl r12, #{int(32 * math.ceil(infmap_c_api1/8) * kernel_w_api1 * kernel_h_api1 * math.ceil(kernel_n_api1/4))}\n')
                fid1.write('ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n')
        else:
            fid1.write(f'setrl r12, #{int(math.ceil(infmap_c_api1/8) * kernel_w_api1 * kernel_h_api1 * math.ceil(kernel_n_api1/4))}\n')
            fid1.write('setrl r14, #1\n')
            if bit4_en:
                fid1.write('ares mode=master1,io=1,idle=0,extend=1,step=16\n')
            else:
                fid1.write('ares mode=master1,io=0,idle=0,extend=0,step=32\n')
        fid1.write('//slave ------------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        fid1.write(f'setrl r18,#{int(math.ceil(infmap_c_api1/8) * kernel_w_api1 * kernel_h_api1 * math.ceil(kernel_n_api1/4) * 32)}     //W[15: 0]\n')
        fid1.write('setrh r18,#1      //H[15: 0]\n')
        fid1.write('setrl r19,#1      //C[15: 0]\n')
        fid1.write('setrl r20,#4096   //grp_oft_addr0[15: 0]\n')
        fid1.write('setrh r20,#6144   //grp_oft_addr1[15: 0]\n')
        fid1.write('dstm0 slave0,mode=normal,blk=0,precision=0\n')
        if ahb_en:
            fid1.write('dstm0 slave0,inband=128bit\n')
            fid1.write('dstm0 slave0,outband=256bit\n')
            fid1.write('init start-busrd,start-slave0\n')
            fid1.write('wait busrd,slave0\n')
        else:
            fid1.write('dstm0 slave0,inband=256bit\n')
            fid1.write('dstm0 slave0,outband=256bit\n')
            fid1.write('init start-master1,start-slave0\n')
            fid1.write('wait master1,slave0\n')
        
        # ==================== API2 Weight Loading ====================
        fid1.write('//================================================\n')
        fid1.write('//load api2 weight\n')
        fid1.write('//================================================\n')
        fid1.write('//connect ----------------------------------------\n')
        if ahb_en:
            fid1.write('mnts sel=slv,din=bs\n')
        else:
            fid1.write('mnts sel=iord,ch0=m1\n')
            fid1.write('mnts sel=mas1,p0=iord0\n')
            fid1.write('mnts sel=slv,din=m1\n')
        fid1.write('mnts sel=mem,wr=on\n')
        fid1.write('//master1 -----------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        # fid1.write(f'setr  r8, #{kernel_addr_api2}\n')
        fid1.write(f'ldro r8, r0, #8\n')
        fid1.write(f'add r8, #{int(kernel_oaddr_api2_incr)}\n')   

        fid1.write('setrl r13, #1\n')
        fid1.write('setrh r13, #1\n')
        if ahb_en:
            if bit4_en:
                fid1.write(f'setrl r12, #{int(16 * math.ceil(infmap_c_api2/8) * kernel_w_api2 * kernel_h_api2 * math.ceil(kernel_n_api2/4))}\n')
                fid1.write('ares mode=busrd,cfg=0,extend=1,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n')
            else:
                fid1.write(f'setrl r12, #{int(32 * math.ceil(infmap_c_api2/8) * kernel_w_api2 * kernel_h_api2 * math.ceil(kernel_n_api2/4))}\n')
                fid1.write('ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n')
        else:
            fid1.write(f'setrl r12, #{int(math.ceil(infmap_c_api2/8) * kernel_w_api2 * kernel_h_api2 * math.ceil(kernel_n_api2/4))}\n')
            fid1.write('setrl r14, #1\n')
            if bit4_en:
                fid1.write('ares mode=master1,io=1,idle=0,extend=1,step=16\n')
            else:
                fid1.write('ares mode=master1,io=0,idle=0,extend=0,step=32\n')
        fid1.write('//slave ------------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        fid1.write(f'setrl r18,#{int(math.ceil(infmap_c_api2/8) * kernel_w_api2 * kernel_h_api2 * math.ceil(kernel_n_api2/4) * 32)}     //W[15: 0]\n')
        fid1.write('setrh r18,#1      //H[15: 0]\n')
        fid1.write('setrl r19,#1      //C[15: 0]\n')
        fid1.write(f'setrl r20,#{int(4096 + kernel_oaddr_api2_incr)}   //grp_oft_addr0[15: 0]\n')
        fid1.write(f'setrh r20,#{int(6144 + kernel_oaddr_api2_incr)}   //grp_oft_addr1[15: 0]\n')
        fid1.write('dstm0 slave0,mode=normal,blk=0,precision=0\n')
        if ahb_en:
            fid1.write('dstm0 slave0,inband=128bit\n')
            fid1.write('dstm0 slave0,outband=256bit\n')
            fid1.write('init start-busrd,start-slave0\n')
            fid1.write('wait busrd,slave0\n')
        else:
            fid1.write('dstm0 slave0,inband=256bit\n')
            fid1.write('dstm0 slave0,outband=256bit\n')
            fid1.write('init start-master1,start-slave0\n')
            fid1.write('wait master1,slave0\n')
        
        # ==================== API3 Weight Loading ====================
        fid1.write('//================================================\n')
        fid1.write('//load api3 weight\n')
        fid1.write('//================================================\n')
        fid1.write('//connect ----------------------------------------\n')
        if ahb_en:
            fid1.write('mnts sel=slv,din=bs\n')
        else:
            fid1.write('mnts sel=iord,ch0=m1\n')
            fid1.write('mnts sel=mas1,p0=iord0\n')
            fid1.write('mnts sel=slv,din=m1\n')
        fid1.write('mnts sel=mem,wr=on\n')
        fid1.write('//master1 -----------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        # fid1.write(f'setr  r8, #{kernel_addr_api3}\n')
        fid1.write(f'ldro r8, r0, #8\n')
        fid1.write(f'add r8, #{int(kernel_oaddr_api3_incr)}\n')

        fid1.write('setrl r13, #1\n')
        fid1.write('setrh r13, #1\n')
        if ahb_en:
            if bit4_en:
                fid1.write(f'setrl r12, #{int(16 * math.ceil(infmap_c_api3/8) * kernel_w_api3 * kernel_h_api3 * math.ceil(kernel_n_api3/4))}\n')
                fid1.write('ares mode=busrd,cfg=0,extend=1,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n')
            else:
                fid1.write(f'setrl r12, #{int(32 * math.ceil(infmap_c_api3/8) * kernel_w_api3 * kernel_h_api3 * math.ceil(kernel_n_api3/4))}\n')
                fid1.write('ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n')
        else:
            fid1.write(f'setrl r12, #{int(math.ceil(infmap_c_api3/8) * kernel_w_api3 * kernel_h_api3 * math.ceil(kernel_n_api3/4))}\n')
            fid1.write('setrl r14, #1\n')
            if bit4_en:
                fid1.write('ares mode=master1,io=1,idle=0,extend=1,step=16\n')
            else:
                fid1.write('ares mode=master1,io=0,idle=0,extend=0,step=32\n')
        fid1.write('//slave ------------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        fid1.write(f'setrl r18,#{int(math.ceil(infmap_c_api3/8) * kernel_w_api3 * kernel_h_api3 * math.ceil(kernel_n_api3/4) * 32)}     //W[15: 0]\n')
        fid1.write('setrh r18,#1      //H[15: 0]\n')
        fid1.write('setrl r19,#1      //C[15: 0]\n')
        fid1.write(f'setrl r20,#{int(4096 + kernel_oaddr_api3_incr)}   //grp_oft_addr0[15: 0]\n')
        fid1.write(f'setrh r20,#{int(6144 + kernel_oaddr_api3_incr)}   //grp_oft_addr1[15: 0]\n')
        fid1.write('dstm0 slave0,mode=normal,blk=0,precision=0\n')
        if ahb_en:
            fid1.write('dstm0 slave0,inband=128bit\n')
            fid1.write('dstm0 slave0,outband=256bit\n')
            fid1.write('init start-busrd,start-slave0\n')
            fid1.write('wait busrd,slave0\n')
        else:
            fid1.write('dstm0 slave0,inband=256bit\n')
            fid1.write('dstm0 slave0,outband=256bit\n')
            fid1.write('init start-master1,start-slave0\n')
            fid1.write('wait master1,slave0\n')
        
        # ==================== Main Loop ====================
        fid1.write('//================================================\n')
        fid1.write('//load api1 feature map\n')
        fid1.write('//================================================\n')
        # fid1.write(f'movl r1,#{i_addr_api1 % 2**16}\n')
        # fid1.write(f'movh r1,#{i_addr_api1 // 2**16}\n')
        fid1.write(f'ldro r1, r0, #0\n')
        fid1.write(f'movl r2,#{int(i_addr_inc_1st_api1 % 2**16)}\n')
        fid1.write(f'movh r2,#{int(i_addr_inc_1st_api1 // 2**16)}\n')
        fid1.write(f'movl r3,#{int(i_addr_inc_api1 % 2**16)}\n')
        fid1.write(f'movh r3,#{int(i_addr_inc_api1 // 2**16)}\n')
        # fid1.write(f'movl r4,#{o_addr_api3 % 2**16}\n')
        # fid1.write(f'movh r4,#{o_addr_api3 // 2**16}\n')
        fid1.write(f'ldro r4, r0, #4\n')
        fid1.write(f'movl r5,#{int(o_addr_inc_api3 % 2**16)}\n')
        fid1.write(f'movh r5,#{int(o_addr_inc_api3 // 2**16)}\n')
        fid1.write(f'mov r7,#{loop_num}\n')
        fid1.write('__loop_load_feature:\n')
        
        # ==================== API1 Feature Map Loading ====================
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3,hub\n')
        fid1.write('//================================================\n')
        fid1.write('//load api1 feature map\n')
        fid1.write('//================================================\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3,hub\n')
        fid1.write('//connect ----------------------------------------\n')
        if ahb_en_api1:
            fid1.write('mnts sel=slv,din=bs\n')
        else:
            fid1.write('mnts sel=iord,ch0=m1\n')
            fid1.write('mnts sel=mas1,p0=iord0\n')
            fid1.write('mnts sel=slv,din=m1\n')
        fid1.write('mnts sel=mem,wr=on\n')
        fid1.write('//master1/busrd -----------------------------------------\n')
        fid1.write('mov  r8, r1\n')
        fid1.write(f'setr  r9, #{infmap_w_api1}\n')
        fid1.write(f'setr  r10, #{infmap_w_api1 * infmap_h}\n')
        fid1.write(f'setrl r13, #{infmap_h_1st_api1}\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __input_h_branch10_end\n')
        fid1.write(f'setrl r13, #{infmap_h_last_api1}\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __input_h_branch10_end\n')
        fid1.write(f'setrl r13, #{infmap_h_api1}\n')
        fid1.write('__input_h_branch10_end:\n')
        fid1.write(f'setrh r13, #{infmap_c_api1}\n')
        if ahb_en_api1:
            fid1.write(f'setrl r12, #{infmap_w_api1}\n')
            fid1.write('ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n')
        else:
            fid1.write('setrl r14, #1\n')
            fid1.write(f'setrl r12, #{math.ceil(infmap_w_api1/32)}\n')
            fid1.write('ares mode=master1,io=0,idle=0,extend=0,step=32\n')
        fid1.write('//slave -------------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        fid1.write(f'setrl r18,#{infmap_w_api1}     //W[15: 0]\n')
        fid1.write(f'setrh r18,#{infmap_h_1st_api1}     //H[15: 0]\n')
        fid1.write(f'cmp r7, #{loop_num}\n')
        fid1.write('beq __input_h_branch11_end\n')
        fid1.write(f'setrh r18,#{infmap_h_last_api1}     //H[15: 0]\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __input_h_branch11_end\n')
        fid1.write(f'setrh r18,#{infmap_h_api1}     //H[15: 0]\n')
        fid1.write('__input_h_branch11_end:\n')
        fid1.write(f'setrl r19,#{infmap_c_api1}     //C[15: 0]\n')
        fid1.write('setrl r20,#0     //C[15: 0]\n')
        fid1.write('setrh r20,#1024   //grp_oft_addr1[15: 0]\n')
        fid1.write('setrl r21,#2048   //grp_oft_addr2[15: 0]\n')
        fid1.write('setrh r21,#3072   //grp_oft_addr3[15: 0]\n')
        fid1.write(f'dstm0 slave0,mode=rotate,blk=0,format=0,precision=0,stride={stride_w_api1//2}\n')
        if ahb_en_api1:
            fid1.write('dstm0 slave0,inband=128bit\n')
            fid1.write('dstm0 slave0,outband=512bit\n')
            fid1.write('init start-busrd,start-slave0\n')
            fid1.write('wait busrd,slave0\n')
        else:
            fid1.write('dstm0 slave0,inband=256bit\n')
            fid1.write('dstm0 slave0,outband=512bit\n')
            fid1.write('init start-master1,start-slave0\n')
            fid1.write('wait master1,slave0\n')
        
        # ==================== API1 Calculation ====================
        fid1.write('//================================================\n')
        fid1.write('//api1 Calculation\n')
        fid1.write('//================================================\n')
        if bias_api1 or shift_per_ch_en_api1:
            if bias_in_flash_api1:
                fid1.write('mnts sel=mas0,p0=mem,p1=mem,p2=bs\n')
                fid1.write('mnts sel=bs,rd=on\n')
            else:
                fid1.write('mnts sel=iord,ch0=m0p2\n')
                fid1.write('mnts sel=mas0,p0=mem,p1=mem,p2=iord0\n')
        else:
            fid1.write('mnts sel=mas0,p0=mem,p1=mem\n')
        fid1.write('mnts sel=mem,rd0=on,rd1=on\n')
        fid1.write('mnts sel=pe,row=m0l,col=m0h\n')
        fid1.write('mnts sel=iowr,din=pe\n')
        
        if bias_api1 or shift_per_ch_en_api1:
            fid1.write('ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=0,reset=0,mode=0,en=1\n')
        
        # API1 Master Configuration
        fid1.write('////master ------------------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        
        kw_padd_l_ext_api1 = (stride_w_api1 - (paddin_wl_api1 % stride_w_api1)) % stride_w_api1
        if math.ceil((kernel_w_api1 + kw_padd_l_ext_api1) / (stride_w_api1 * 8)) == math.ceil((paddin_wl_api1 + kw_padd_l_ext_api1) / (8 * stride_w_api1)):
            w_padd_l_ext_api1 = math.ceil(paddin_wl_api1 / (8 * stride_w_api1)) - 1
            w_padd_mask_api1 = 0
        else:
            w_padd_l_ext_api1 = math.ceil(paddin_wl_api1 / (8 * stride_w_api1))
            w_padd_mask_api1 = 1 if (paddin_wl_api1 + kw_padd_l_ext_api1) % (8 * stride_w_api1) != 0 else 0
        
        paddin_wl_nor_api1 = paddin_wl_api1 + kw_padd_l_ext_api1
        kernel_w_nor_api1 = kernel_w_api1 + kw_padd_l_ext_api1
        
        if infmap_w_api1 % (8 * stride_w_api1) == 0:
            iw_remainder_api1 = 8 * stride_w_api1
        else:
            iw_remainder_api1 = infmap_w_api1 % (8 * stride_w_api1)
        
        if kernel_w_nor_api1 % (8 * stride_w_api1) == 0:
            kw_remainder_api1 = 8 * stride_w_api1
        else:
            kw_remainder_api1 = kernel_w_nor_api1 % (8 * stride_w_api1)
        
        paddin_wr_nor_api1 = oufmap_w_api1 * stride_w_api1 + kernel_w_api1 - stride_w_api1 - infmap_w_api1 - paddin_wl_api1
        
        if iw_remainder_api1 + paddin_wr_nor_api1 > kw_remainder_api1:
            w_padd_r_ext_api1 = math.ceil((iw_remainder_api1 + paddin_wr_nor_api1 - kw_remainder_api1) / (8 * stride_w_api1))
        else:
            w_padd_r_ext_api1 = 0
        
        paddin_hb_real_1st_api1 = (oufmap_h_1st_api1 - 1) * stride_h_api1 + kernel_h_api1 - paddin_ht_api1 - infmap_h_1st_api1
        paddin_hb_real_api1 = (oufmap_h_api1 - 1) * stride_h_api1 + kernel_h_api1 - infmap_h_api1
        paddin_hb_real_last_api1 = (oufmap_h_last_api1 - 1) * stride_h_api1 + kernel_h_api1 - infmap_h_last_api1
        
        c_map_cnt0_api1 = math.ceil(infmap_c_api1 / 8)
        xc_map_cnt1_api1 = 0
        kw_map_cnt2_api1 = kernel_w_api1 + kw_padd_l_ext_api1
        xkw_map_cnt3_api1 = 4
        kh_map_cnt4_api1 = kernel_h_api1
        xkh_map_cnt5_api1 = 1
        w_map_cnt6_api1 = math.ceil((oufmap_w_api1 - 1 - math.ceil(paddin_wl_api1 / stride_w_api1)) / 8) + 1 + w_padd_l_ext_api1
        xw_map_cnt7_api1 = 1
        h_map_cnt8_1st_api1 = oufmap_h_1st_api1
        h_map_cnt8_last_api1 = oufmap_h_last_api1
        h_map_cnt8_api1 = oufmap_h_api1
        xh_map_cnt9_api1 = 16
        g_map_cnt10_api1 = math.ceil(kernel_n_api1 / 4)
        xg_map_cnt11_api1 = 0
        c_stride_inf_api1 = 1
        c_stride_ker_api1 = 1
        kw_stride_inf_api1 = math.ceil(infmap_c_api1 / 8)
        kw_stride_ker_api1 = math.ceil(infmap_c_api1 / 8)
        kh_stride_inf_api1 = math.ceil(infmap_c_api1 / 8) * math.ceil(infmap_w_api1 / 8 / stride_w_api1) * stride_w_api1
        kh_stride_ker_api1 = math.ceil(infmap_c_api1 / 8) * kernel_w_api1
        w_stride_inf_api1 = math.ceil(infmap_c_api1 / 8) * stride_w_api1
        w_stride_ker_api1 = 0
        h_stride_inf_api1 = math.ceil(infmap_c_api1 / 8) * math.ceil(infmap_w_api1 / 8 / stride_w_api1) * stride_w_api1 * stride_h_api1
        h_stride_ker_api1 = 0
        g_stride_inf_api1 = 0
        g_stride_ker_api1 = kernel_w_api1 * kernel_h_api1 * math.ceil(infmap_c_api1 / 8)
        
        if w_padd_l_ext_api1 == 0 and paddin_ht_api1 == 0:
            inf_base_addr_1st_api1 = 0
        else:
            inf_base_addr_1st_api1 = 2**32 - w_padd_l_ext_api1 * math.ceil(infmap_c_api1 / 8) * stride_w_api1 - paddin_ht_api1 * kh_stride_inf_api1
        
        if w_padd_l_ext_api1 == 0:
            inf_base_addr_api1 = 0
        else:
            inf_base_addr_api1 = 2**32 - w_padd_l_ext_api1 * math.ceil(infmap_c_api1 / 8) * stride_w_api1
        
        if kw_padd_l_ext_api1 == 0:
            ker_base_addr_api1 = 0
        else:
            ker_base_addr_api1 = 2**32 - kw_padd_l_ext_api1 * math.ceil(infmap_c_api1 / 8)
        
        # Write API1 master configuration
        fid1.write(f'setrl r8, #{c_map_cnt0_api1}   //S+T\n')
        fid1.write(f'setrh r8, #{xc_map_cnt1_api1}   //S+T\n')
        fid1.write(f'setrl r9, #{kh_map_cnt4_api1}   //R+W\n')
        fid1.write(f'setrh r9, #{xkh_map_cnt5_api1}   //R+W\n')
        fid1.write('ares mode=master0,sel=select0,chs[1111],sel_row0,cmc[01000100],ces[00]\n')
        fid1.write(f'setrl r8, #{kw_map_cnt2_api1}   //S+T\n')
        fid1.write(f'setrh r8, #{xkw_map_cnt3_api1}   //S+T\n')
        fid1.write(f'setrl r9, #{w_map_cnt6_api1}   //R+W\n')
        fid1.write(f'setrh r9, #{xw_map_cnt7_api1}   //R+W\n')
        fid1.write('ares mode=master0,sel=select0,chs[1111],sel_row1,cmc[01000100],ces[00]\n')
        fid1.write(f'setrl r8, #{h_map_cnt8_1st_api1}   //S+T\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __inf_base_addr15_end\n')
        fid1.write(f'setrl r8, #{h_map_cnt8_last_api1}   //S+T\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __inf_base_addr15_end\n')
        fid1.write(f'setrl r8, #{h_map_cnt8_api1}   //S+T\n')
        fid1.write('__inf_base_addr15_end:\n')
        fid1.write(f'setrh r8, #{xh_map_cnt9_api1}   //S+T\n')
        fid1.write(f'setrl r9, #{g_map_cnt10_api1}   //R+W\n')
        fid1.write(f'setrh r9, #{xg_map_cnt11_api1}   //R+W\n')
        fid1.write('ares mode=master0,sel=select0,chs[1111],sel_row2,cmc[01000100],ces[00]\n')
        fid1.write('ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line1,elf[0001],efcs[10101010]\n')
        fid1.write('ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line3,elf[0001],efcs[10101010]\n')
        
        # API1 infmap P1 address
        fid1.write(f'setrl r10,#{c_stride_inf_api1}\n')
        fid1.write(f'setrl r11,#{kh_stride_inf_api1}\n')
        fid1.write(f'setrl r12,#{kw_stride_inf_api1}\n')
        fid1.write(f'setrl r13,#{w_stride_inf_api1}\n')
        fid1.write('setrl r19,#3     //P1-lensel\n')
        fid1.write(f'setrl r20,#{(0 + inf_base_addr_1st_api1 % 2**16) % 2**16}     //P10-BASEADDR\n')
        fid1.write(f'setrh r20,#{(1024 + inf_base_addr_1st_api1 % 2**16) % 2**16}     //P11-BASEADDR\n')
        fid1.write(f'setrl r21,#{(2048 + inf_base_addr_1st_api1 % 2**16) % 2**16}     //P12-BASEADDR\n')
        fid1.write(f'setrh r21,#{(3072 + inf_base_addr_1st_api1 % 2**16) % 2**16}     //P13-BASEADDR\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __inf_base_addr12_end\n')
        fid1.write(f'setrl r20,#{(0 + inf_base_addr_api1 % 2**16) % 2**16}     //P10-BASEADDR\n')
        fid1.write(f'setrh r20,#{(1024 + inf_base_addr_api1 % 2**16) % 2**16}     //P11-BASEADDR\n')
        fid1.write(f'setrl r21,#{(2048 + inf_base_addr_api1 % 2**16) % 2**16}     //P12-BASEADDR\n')
        fid1.write(f'setrh r21,#{(3072 + inf_base_addr_api1 % 2**16) % 2**16}     //P13-BASEADDR\n')
        fid1.write('__inf_base_addr12_end:\n')
        fid1.write('ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[01010101]\n')
        fid1.write(f'setrl r10,#{h_stride_inf_api1}\n')
        fid1.write(f'setrl r11,#{g_stride_inf_api1}\n')
        fid1.write('ares mode=master0,sel=select2,sel_port1,sel_high8,sel_master_over0,eac[0000],cas[00000101]\n')
        
        # API1 infmap P0 address
        fid1.write(f'setrl r10,#{c_stride_ker_api1}\n')
        fid1.write(f'setrl r11,#{kh_stride_ker_api1}\n')
        fid1.write(f'setrl r12,#{kw_stride_ker_api1}\n')
        fid1.write(f'setrl r13,#{w_stride_ker_api1}\n')
        fid1.write('setrl r19,#2     //P0-lensel\n')
        fid1.write(f'setrl r20,#{(4096 + ker_base_addr_api1 % 2**16) % 2**16}     //P00-BASEADDR\n')
        fid1.write(f'setrh r20,#{(6144 + ker_base_addr_api1 % 2**16) % 2**16}     //P01-BASEADDR\n')
        fid1.write('ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over10,eac[0000],cas[01010101]\n')
        fid1.write(f'setrl r10,#{h_stride_ker_api1}\n')
        fid1.write(f'setrl r11,#{g_stride_ker_api1}\n')
        # fid1.write(f'setr  r14,#{bias_addr_api1}   //P0-BASEADDR\n')
        fid1.write(f'ldro r14, r0, #12\n')
        fid1.write(f'setrl r17,#{1 + bias_api1 * 2**13 + shift_per_ch_en_api1 * 2**15}\n')
        fid1.write('setrh r17,#788     //P0P1 read from lm\n')
        fid1.write(f'setrl r18,#{kernel_w_nor_api1 + int(math.log2(stride_w_api1)) * 2**4 + int(math.log2(stride_h_api1)) * 2**6 + paddin_wl_nor_api1 * 2**8 + paddin_ht_api1 * 2**12}\n')
        fid1.write(f'setrh r18,#{(kernel_h_api1 - paddin_hb_real_1st_api1 - 1) * 2**2 + w_padd_l_ext_api1 * 2**8 + w_padd_r_ext_api1 * 2**10 + kw_padd_l_ext_api1 * 2**13 + w_padd_mask_api1 * 2**15}\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __input_h_branch13_end\n')
        fid1.write(f'setrl r18,#{kernel_w_nor_api1 + int(math.log2(stride_w_api1)) * 2**4 + int(math.log2(stride_h_api1)) * 2**6 + paddin_wl_nor_api1 * 2**8}\n')
        fid1.write(f'setrh r18,#{(kernel_h_api1 - paddin_hb_real_last_api1 - 1) * 2**2 + w_padd_l_ext_api1 * 2**8 + w_padd_r_ext_api1 * 2**10 + kw_padd_l_ext_api1 * 2**13 + w_padd_mask_api1 * 2**15}\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __input_h_branch13_end\n')
        fid1.write(f'setrl r18,#{kernel_w_nor_api1 + int(math.log2(stride_w_api1)) * 2**4 + int(math.log2(stride_h_api1)) * 2**6 + paddin_wl_nor_api1 * 2**8}\n')
        fid1.write(f'setrh r18,#{(kernel_h_api1 - paddin_hb_real_api1 - 1) * 2**2 + w_padd_l_ext_api1 * 2**8 + w_padd_r_ext_api1 * 2**10 + kw_padd_l_ext_api1 * 2**13 + w_padd_mask_api1 * 2**15}\n')
        fid1.write('__input_h_branch13_end:\n')
        fid1.write('ares mode=master0,sel=select2,sel_port0,sel_high8,sel_master_over10,eac[0000],cas[00000101]\n')
        
        fid1.write(f'setrl r15,#{1 * 16 + 2 * 4 + 1}\n')
        fid1.write('ares mode=master0,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour4,sel_dp1\n')
        fid1.write(f'setrh r16,#{(int(math.log2(stride_w_api1)) + 2) * 2**8 + 2 + 32}\n')
        if stride_w_api1 != 1:
            fid1.write('ares mode=master0,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour4,sel_dp1\n')
        else:
            fid1.write('ares mode=master0,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour4,sel_dp1\n')
        fid1.write('setrl r16,#0x0000\n')
        fid1.write('ares mode=master0,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour4,sel_dp0\n')
        
        # API1 PE configuration
        fid1.write('//------------------ pe config -------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        fid1.write(f'setrl r8,  #0x{relux_param_api1:x}\n')
        fid1.write(f'setr  r21, #0x{ow_num_api1 * 2**16 + ow_last_msk_api1 * 2**8 + ow_1st_msk_api1:x}\n')

        fid1.write(f'ldro r23, r0, #20\n')
        # fid1.write(f'setrl r23, #0x{cnn_shift_total_api1:x}       // SHIFT_VALUE\n')
        fid1.write(f'setrh r23, #0x201{shift_per_ch_en_api1 * 3:x}    // SHIFT_MODE\n')

        fid1.write('setrl r24, #0x00FF     // MMAC0\n')
        fid1.write('setrh r24, #0x00FF     // MMAC1\n')
        fid1.write('setrl r25, #0x00FF     // MMAC2\n')
        fid1.write('setrh r25, #0x00FF     // MMAC3\n')
        fid1.write(f'setrl r26, #0x0{relux_api1:x}84    // SIGN_DET\n')
        fid1.write(f'setrh r26, #0x00{int(math.log2(o_precision_api1)) - 3:x}2    // OUTPUT FORMAT\n')
        fid1.write(f'setr  r27, #{math.ceil(infmap_c_api1/8) * kernel_h_api1 - 1}         // INTEGR LENGTH\n')
        fid1.write(f'dprc  intgnet=1,comshift=3,outlayer=0,intgnet-mode=1,outlayer-mode={5 - int(math.log2(o_precision_api1))}\n')
        
        # API1 IOW configuration
        fid1.write('//---------------- iow config -----------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        # fid1.write(f'movl r20,#{o_addr_api1 % 2**16}\n')
        # fid1.write(f'movh r20,#{o_addr_api1 // 2**16}\n')
        fid1.write(f'ldro r20, r0, #16\n')
        fid1.write(f'setr  r18,#{oufmap_w_api1 * oufmap_h_1st_api1 * o_precision_api1 / 8}    //channel length\n')
        fid1.write(f'setr  r21,#{oufmap_w_api1 * oufmap_h_1st_api1 * o_precision_api1 / 8}    //interval\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __output_h_branch14_end\n')
        fid1.write(f'setr  r18,#{oufmap_w_api1 * oufmap_h_last_api1 * o_precision_api1 / 8}    //channel length\n')
        fid1.write(f'setr  r21,#{oufmap_w_api1 * oufmap_h_last_api1 * o_precision_api1 / 8}    //interval\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __output_h_branch14_end\n')
        fid1.write(f'setr  r18,#{oufmap_w_api1 * oufmap_h_api1 * o_precision_api1 / 8}    //channel length\n')
        fid1.write(f'setr  r21,#{oufmap_w_api1 * oufmap_h_api1 * o_precision_api1 / 8}    //interval\n')
        fid1.write('__output_h_branch14_end:\n')
        fid1.write(f'setrl r19,#{kernel_n_api1}    //channel number\n')
        fid1.write(f'iowr bw={o_precision_api1 * 8}bit,ch3=1,ch2=1,ch1=1,ch0=1\n')
        if (bias_api1 or shift_per_ch_en_api1) and bias_in_flash_api1:
            fid1.write('init start-master0,start-pe,start-iowr,start-busrd\n')
            fid1.write('wait master0,pe,iowr,busrd\n')
        else:
            fid1.write('init start-master0,start-pe,start-iowr\n')
            fid1.write('wait master0,pe,iowr\n')
        
        # ==================== API2 Feature Map Loading ====================
        fid1.write('//================================================\n')
        fid1.write('//load api2 feature map\n')
        fid1.write('//================================================\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3,hub\n')
        fid1.write('//connect ----------------------------------------\n')
        if ahb_en_api2:
            fid1.write('mnts sel=slv,din=bs\n')
        else:
            fid1.write('mnts sel=iord,ch0=m1\n')
            fid1.write('mnts sel=mas1,p0=iord0\n')
            fid1.write('mnts sel=slv,din=m1\n')
        fid1.write('mnts sel=mem,wr=on\n')
        fid1.write('//master1/busrd -----------------------------------------\n')
        # fid1.write(f'setr  r8, #{o_addr_api1}\n')
        fid1.write(f'ldro r8, r0, #16\n')
        fid1.write(f'setr  r9, #{infmap_w_api2}\n')
        fid1.write(f'setr  r10, #{infmap_w_api2 * infmap_h_1st_api2}\n')
        fid1.write(f'setrl r13, #{infmap_h_1st_api2}\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __input_h_branch20_end\n')
        fid1.write(f'setr  r10, #{infmap_w_api2 * infmap_h_last_api2}\n')
        fid1.write(f'setrl r13, #{infmap_h_last_api2}\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __input_h_branch20_end\n')
        fid1.write(f'setr  r10, #{infmap_w_api2 * infmap_h_api2}\n')
        fid1.write(f'setrl r13, #{infmap_h_api2}\n')
        fid1.write('__input_h_branch20_end:\n')
        fid1.write(f'setrh r13, #{infmap_c_api2}\n')
        if ahb_en_api2:
            fid1.write(f'setrl r12, #{infmap_w_api2}\n')
            fid1.write('ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n')
        else:
            fid1.write('setrl r14, #1\n')
            fid1.write(f'setrl r12, #{math.ceil(infmap_w_api2/32)}\n')
            fid1.write('ares mode=master1,io=0,idle=0,extend=0,step=32\n')
        fid1.write('//slave -------------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        fid1.write(f'setrl r18,#{infmap_w_api2}     //W[15: 0]\n')
        fid1.write(f'setrh r18,#{infmap_h_1st_api2}     //H[15: 0]\n')
        fid1.write(f'cmp r7, #{loop_num}\n')
        fid1.write('beq __input_h_branch21_end\n')
        fid1.write(f'setrh r18,#{infmap_h_last_api2}     //H[15: 0]\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __input_h_branch21_end\n')
        fid1.write(f'setrh r18,#{infmap_h_api2}     //H[15: 0]\n')
        fid1.write('__input_h_branch21_end:\n')
        fid1.write(f'setrl r19,#{infmap_c_api2}     //C[15: 0]\n')
        fid1.write('setrh r20,#1024   //grp_oft_addr1[15: 0]\n')
        fid1.write('setrl r21,#2048   //grp_oft_addr2[15: 0]\n')
        fid1.write('setrh r21,#3072   //grp_oft_addr3[15: 0]\n')
        fid1.write(f'dstm0 slave0,mode=rotate,blk=0,format=0,precision=0,stride={stride_w_api2//2}\n')
        if ahb_en_api2:
            fid1.write('dstm0 slave0,inband=128bit\n')
            fid1.write('dstm0 slave0,outband=512bit\n')
            fid1.write('init start-busrd,start-slave0\n')
            fid1.write('wait busrd,slave0\n')
        else:
            fid1.write('dstm0 slave0,inband=256bit\n')
            fid1.write('dstm0 slave0,outband=512bit\n')
            fid1.write('init start-master1,start-slave0\n')
            fid1.write('wait master1,slave0\n')
        
        # ==================== API2 Calculation ====================
        fid1.write('//================================================\n')
        fid1.write('//api2 Calculation\n')
        fid1.write('//================================================\n')
        if bias_api2 or shift_per_ch_en_api2:
            if bias_in_flash_api2:
                fid1.write('mnts sel=mas0,p0=mem,p1=mem,p2=bs\n')
                fid1.write('mnts sel=bs,rd=on\n')
            else:
                fid1.write('mnts sel=iord,ch0=m0p2\n')
                fid1.write('mnts sel=mas0,p0=mem,p1=mem,p2=iord0\n')
        else:
            fid1.write('mnts sel=mas0,p0=mem,p1=mem\n')
        fid1.write('mnts sel=mem,rd0=on,rd1=on\n')
        fid1.write('mnts sel=pe,row=m0l,col=m0h\n')
        fid1.write('mnts sel=iowr,din=pe\n')
        
        if bias_api2 or shift_per_ch_en_api2:
            fid1.write('ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=0,reset=0,mode=0,en=1\n')
        
        # API2 Master Configuration (similar to API1 but with API2 parameters)
        fid1.write('////master ------------------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        
        kw_padd_l_ext_api2 = (stride_w_api2 - (paddin_wl_api2 % stride_w_api2)) % stride_w_api2
        if math.ceil((kernel_w_api2 + kw_padd_l_ext_api2) / (stride_w_api2 * 8)) == math.ceil((paddin_wl_api2 + kw_padd_l_ext_api2) / (8 * stride_w_api2)):
            w_padd_l_ext_api2 = math.ceil(paddin_wl_api2 / (8 * stride_w_api2)) - 1
            w_padd_mask_api2 = 0
        else:
            w_padd_l_ext_api2 = math.ceil(paddin_wl_api2 / (8 * stride_w_api2))
            w_padd_mask_api2 = 1 if (paddin_wl_api2 + kw_padd_l_ext_api2) % (8 * stride_w_api2) != 0 else 0
        
        paddin_wl_nor_api2 = paddin_wl_api2 + kw_padd_l_ext_api2
        kernel_w_nor_api2 = kernel_w_api2 + kw_padd_l_ext_api2
        
        if infmap_w_api2 % (8 * stride_w_api2) == 0:
            iw_remainder_api2 = 8 * stride_w_api2
        else:
            iw_remainder_api2 = infmap_w_api2 % (8 * stride_w_api2)
        
        if kernel_w_nor_api2 % (8 * stride_w_api2) == 0:
            kw_remainder_api2 = 8 * stride_w_api2
        else:
            kw_remainder_api2 = kernel_w_nor_api2 % (8 * stride_w_api2)
        
        paddin_wr_nor_api2 = oufmap_w_api2 * stride_w_api2 + kernel_w_api2 - stride_w_api2 - infmap_w_api2 - paddin_wl_api2
        
        if iw_remainder_api2 + paddin_wr_nor_api2 > kw_remainder_api2:
            w_padd_r_ext_api2 = math.ceil((iw_remainder_api2 + paddin_wr_nor_api2 - kw_remainder_api2) / (8 * stride_w_api2))
        else:
            w_padd_r_ext_api2 = 0
        
        paddin_hb_real_1st_api2 = (oufmap_h_1st_api2 - 1) * stride_h_api2 + kernel_h_api2 - paddin_ht_api2 - infmap_h_1st_api2
        paddin_hb_real_api2 = (oufmap_h_api2 - 1) * stride_h_api2 + kernel_h_api2 - infmap_h_api2
        paddin_hb_real_last_api2 = (oufmap_h_last_api2 - 1) * stride_h_api2 + kernel_h_api2 - infmap_h_last_api2
        
        c_map_cnt0_api2 = math.ceil(infmap_c_api2 / 8)
        xc_map_cnt1_api2 = 0
        kw_map_cnt2_api2 = kernel_w_api2 + kw_padd_l_ext_api2
        xkw_map_cnt3_api2 = 4
        kh_map_cnt4_api2 = kernel_h_api2
        xkh_map_cnt5_api2 = 1
        w_map_cnt6_api2 = math.ceil((oufmap_w_api2 - 1 - math.ceil(paddin_wl_api2 / stride_w_api2)) / 8) + 1 + w_padd_l_ext_api2
        xw_map_cnt7_api2 = 1
        h_map_cnt8_1st_api2 = oufmap_h_1st_api2
        h_map_cnt8_last_api2 = oufmap_h_last_api2
        h_map_cnt8_api2 = oufmap_h_api2
        xh_map_cnt9_api2 = 16
        g_map_cnt10_api2 = math.ceil(kernel_n_api2 / 4)
        xg_map_cnt11_api2 = 0
        c_stride_inf_api2 = 1
        c_stride_ker_api2 = 1
        kw_stride_inf_api2 = math.ceil(infmap_c_api2 / 8)
        kw_stride_ker_api2 = math.ceil(infmap_c_api2 / 8)
        kh_stride_inf_api2 = math.ceil(infmap_c_api2 / 8) * math.ceil(infmap_w_api2 / 8 / stride_w_api2) * stride_w_api2
        kh_stride_ker_api2 = math.ceil(infmap_c_api2 / 8) * kernel_w_api2
        w_stride_inf_api2 = math.ceil(infmap_c_api2 / 8) * stride_w_api2
        w_stride_ker_api2 = 0
        h_stride_inf_api2 = math.ceil(infmap_c_api2 / 8) * math.ceil(infmap_w_api2 / 8 / stride_w_api2) * stride_w_api2 * stride_h_api2
        h_stride_ker_api2 = 0
        g_stride_inf_api2 = 0
        g_stride_ker_api2 = kernel_w_api2 * kernel_h_api2 * math.ceil(infmap_c_api2 / 8)
        
        if w_padd_l_ext_api2 == 0 and paddin_ht_api2 == 0:
            inf_base_addr_1st_api2 = 0
        else:
            inf_base_addr_1st_api2 = 2**32 - w_padd_l_ext_api2 * math.ceil(infmap_c_api2 / 8) * stride_w_api2 - paddin_ht_api2 * kh_stride_inf_api2
        
        if w_padd_l_ext_api2 == 0:
            inf_base_addr_api2 = 0
        else:
            inf_base_addr_api2 = 2**32 - w_padd_l_ext_api2 * math.ceil(infmap_c_api2 / 8) * stride_w_api2
        
        if kw_padd_l_ext_api2 == 0:
            ker_base_addr_api2 = 0
        else:
            ker_base_addr_api2 = 2**32 - kw_padd_l_ext_api2 * math.ceil(infmap_c_api2 / 8)
        
        # Write API2 master configuration
        fid1.write(f'setrl r8, #{c_map_cnt0_api2}   //S+T\n')
        fid1.write(f'setrh r8, #{xc_map_cnt1_api2}   //S+T\n')
        fid1.write(f'setrl r9, #{kh_map_cnt4_api2}   //R+W\n')
        fid1.write(f'setrh r9, #{xkh_map_cnt5_api2}   //R+W\n')
        fid1.write('ares mode=master0,sel=select0,chs[1111],sel_row0,cmc[01000100],ces[00]\n')
        fid1.write(f'setrl r8, #{kw_map_cnt2_api2}   //S+T\n')
        fid1.write(f'setrh r8, #{xkw_map_cnt3_api2}   //S+T\n')
        fid1.write(f'setrl r9, #{w_map_cnt6_api2}   //R+W\n')
        fid1.write(f'setrh r9, #{xw_map_cnt7_api2}   //R+W\n')
        fid1.write('ares mode=master0,sel=select0,chs[1111],sel_row1,cmc[01000100],ces[00]\n')
        fid1.write(f'setrl r8, #{h_map_cnt8_1st_api2}   //S+T\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __inf_base_addr25_end\n')
        fid1.write(f'setrl r8, #{h_map_cnt8_last_api2}   //S+T\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __inf_base_addr25_end\n')
        fid1.write(f'setrl r8, #{h_map_cnt8_api2}   //S+T\n')
        fid1.write('__inf_base_addr25_end:\n')
        fid1.write(f'setrh r8, #{xh_map_cnt9_api2}   //S+T\n')
        fid1.write(f'setrl r9, #{g_map_cnt10_api2}   //R+W\n')
        fid1.write(f'setrh r9, #{xg_map_cnt11_api2}   //R+W\n')
        fid1.write('ares mode=master0,sel=select0,chs[1111],sel_row2,cmc[01000100],ces[00]\n')
        fid1.write('ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line1,elf[0001],efcs[10101010]\n')
        fid1.write('ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line3,elf[0001],efcs[10101010]\n')
        
        # API2 infmap P1 address
        fid1.write(f'setrl r10,#{c_stride_inf_api2}\n')
        fid1.write(f'setrl r11,#{kh_stride_inf_api2}\n')
        fid1.write(f'setrl r12,#{kw_stride_inf_api2}\n')
        fid1.write(f'setrl r13,#{w_stride_inf_api2}\n')
        fid1.write('setrl r19,#3     //P1-lensel\n')
        fid1.write(f'setrl r20,#{(0 + inf_base_addr_1st_api2 % 2**16) % 2**16}     //P10-BASEADDR\n')
        fid1.write(f'setrh r20,#{(1024 + inf_base_addr_1st_api2 % 2**16) % 2**16}     //P11-BASEADDR\n')
        fid1.write(f'setrl r21,#{(2048 + inf_base_addr_1st_api2 % 2**16) % 2**16}     //P12-BASEADDR\n')
        fid1.write(f'setrh r21,#{(3072 + inf_base_addr_1st_api2 % 2**16) % 2**16}     //P13-BASEADDR\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __inf_base_addr22_end\n')
        fid1.write(f'setrl r20,#{(0 + inf_base_addr_api2 % 2**16) % 2**16}     //P10-BASEADDR\n')
        fid1.write(f'setrh r20,#{(1024 + inf_base_addr_api2 % 2**16) % 2**16}     //P11-BASEADDR\n')
        fid1.write(f'setrl r21,#{(2048 + inf_base_addr_api2 % 2**16) % 2**16}     //P12-BASEADDR\n')
        fid1.write(f'setrh r21,#{(3072 + inf_base_addr_api2 % 2**16) % 2**16}     //P13-BASEADDR\n')
        fid1.write('__inf_base_addr22_end:\n')
        fid1.write('ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[01010101]\n')
        fid1.write(f'setrl r10,#{h_stride_inf_api2}\n')
        fid1.write(f'setrl r11,#{g_stride_inf_api2}\n')
        fid1.write('ares mode=master0,sel=select2,sel_port1,sel_high8,sel_master_over0,eac[0000],cas[00000101]\n')
        
        # API2 infmap P0 address
        fid1.write(f'setrl r10,#{c_stride_ker_api2}\n')
        fid1.write(f'setrl r11,#{kh_stride_ker_api2}\n')
        fid1.write(f'setrl r12,#{kw_stride_ker_api2}\n')
        fid1.write(f'setrl r13,#{w_stride_ker_api2}\n')
        fid1.write('setrl r19,#2     //P0-lensel\n')
        fid1.write(f'setrl r20,#{(4096 + kernel_oaddr_api2_incr + ker_base_addr_api2 % 2**16) % 2**16}     //P00-BASEADDR\n')
        fid1.write(f'setrh r20,#{(6144 + kernel_oaddr_api2_incr + ker_base_addr_api2 % 2**16) % 2**16}     //P01-BASEADDR\n')
        fid1.write('ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over10,eac[0000],cas[01010101]\n')
        fid1.write(f'setrl r10,#{h_stride_ker_api2}\n')
        fid1.write(f'setrl r11,#{g_stride_ker_api2}\n')
        # fid1.write(f'setr  r14,#{bias_addr_api2}   //P0-BASEADDR\n')
        fid1.write(f'ldro r14, r0, #12\n')
        fid1.write(f'add r14, #{kernel_n_api1 * 4}\n')

        fid1.write(f'setrl r17,#{1 + bias_api2 * 2**13 + shift_per_ch_en_api2 * 2**15}\n')
        fid1.write('setrh r17,#788     //P0P1 read from lm\n')
        fid1.write(f'setrl r18,#{kernel_w_nor_api2 + int(math.log2(stride_w_api2)) * 2**4 + int(math.log2(stride_h_api2)) * 2**6 + paddin_wl_nor_api2 * 2**8 + paddin_ht_api2 * 2**12}\n')
        fid1.write(f'setrh r18,#{(kernel_h_api2 - paddin_hb_real_1st_api2 - 1) * 2**2 + w_padd_l_ext_api2 * 2**8 + w_padd_r_ext_api2 * 2**10 + kw_padd_l_ext_api2 * 2**13 + w_padd_mask_api2 * 2**15}\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __input_h_branch23_end\n')
        fid1.write(f'setrl r18,#{kernel_w_nor_api2 + int(math.log2(stride_w_api2)) * 2**4 + int(math.log2(stride_h_api2)) * 2**6 + paddin_wl_nor_api2 * 2**8}\n')
        fid1.write(f'setrh r18,#{(kernel_h_api2 - paddin_hb_real_last_api2 - 1) * 2**2 + w_padd_l_ext_api2 * 2**8 + w_padd_r_ext_api2 * 2**10 + kw_padd_l_ext_api2 * 2**13 + w_padd_mask_api2 * 2**15}\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __input_h_branch23_end\n')
        fid1.write(f'setrl r18,#{kernel_w_nor_api2 + int(math.log2(stride_w_api2)) * 2**4 + int(math.log2(stride_h_api2)) * 2**6 + paddin_wl_nor_api2 * 2**8}\n')
        fid1.write(f'setrh r18,#{(kernel_h_api2 - paddin_hb_real_api2 - 1) * 2**2 + w_padd_l_ext_api2 * 2**8 + w_padd_r_ext_api2 * 2**10 + kw_padd_l_ext_api2 * 2**13 + w_padd_mask_api2 * 2**15}\n')
        fid1.write('__input_h_branch23_end:\n')
        fid1.write('ares mode=master0,sel=select2,sel_port0,sel_high8,sel_master_over10,eac[0000],cas[00000101]\n')
        
        fid1.write(f'setrl r15,#{1 * 16 + 2 * 4 + 1}\n')
        fid1.write('ares mode=master0,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour4,sel_dp1\n')
        fid1.write(f'setrh r16,#{(int(math.log2(stride_w_api2)) + 2) * 2**8 + 2 + 32}\n')
        if stride_w_api2 != 1:
            fid1.write('ares mode=master0,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour4,sel_dp1\n')
        else:
            fid1.write('ares mode=master0,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour4,sel_dp1\n')
        fid1.write('setrl r16,#0x0000\n')
        fid1.write('ares mode=master0,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour4,sel_dp0\n')
        
        # API2 PE configuration
        fid1.write('//------------------ pe config -------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        fid1.write(f'setrl r8,  #0x{relux_param_api2:x}\n')
        fid1.write(f'setr  r21, #0x{ow_num_api2 * 2**16 + ow_last_msk_api2 * 2**8 + ow_1st_msk_api2:x}\n')
        
        fid1.write(f'ldro r23, r0, #24\n')
        # fid1.write(f'setrl r23, #0x{cnn_shift_total_api2:x}       // SHIFT_VALUE\n')
        fid1.write(f'setrh r23, #0x201{shift_per_ch_en_api2 * 3:x}    // SHIFT_MODE\n')

        fid1.write('setrl r24, #0x00FF     // MMAC0\n')
        fid1.write('setrh r24, #0x00FF     // MMAC1\n')
        fid1.write('setrl r25, #0x00FF     // MMAC2\n')
        fid1.write('setrh r25, #0x00FF     // MMAC3\n')
        fid1.write(f'setrl r26, #0x0{relux_api2:x}84    // SIGN_DET\n')
        fid1.write(f'setrh r26, #0x00{int(math.log2(o_precision_api2)) - 3:x}2    // OUTPUT FORMAT\n')
        fid1.write(f'setr  r27, #{math.ceil(infmap_c_api2/8) * kernel_h_api2 - 1}         // INTEGR LENGTH\n')
        fid1.write(f'dprc  intgnet=1,comshift=3,outlayer=0,intgnet-mode=1,outlayer-mode={5 - int(math.log2(o_precision_api2))}\n')
        
        # API2 IOW configuration
        fid1.write('//---------------- iow config -----------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        # fid1.write(f'movl r20,#{o_addr_api1 % 2**16}\n')
        # fid1.write(f'movh r20,#{o_addr_api1 // 2**16}\n')
        fid1.write(f'ldro r20, r0, #16\n')
        fid1.write(f'setr  r18,#{oufmap_w_api2 * oufmap_h_1st_api2 * o_precision_api2 / 8}    //channel length\n')
        fid1.write(f'setr  r21,#{oufmap_w_api2 * oufmap_h_1st_api2 * o_precision_api2 / 8}    //interval\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __output_h_branch24_end\n')
        fid1.write(f'setr  r18,#{oufmap_w_api2 * oufmap_h_last_api2 * o_precision_api2 / 8}    //channel length\n')
        fid1.write(f'setr  r21,#{oufmap_w_api2 * oufmap_h_last_api2 * o_precision_api2 / 8}    //interval\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __output_h_branch24_end\n')
        fid1.write(f'setr  r18,#{oufmap_w_api2 * oufmap_h_api2 * o_precision_api2 / 8}    //channel length\n')
        fid1.write(f'setr  r21,#{oufmap_w_api2 * oufmap_h_api2 * o_precision_api2 / 8}    //interval\n')
        fid1.write('__output_h_branch24_end:\n')
        fid1.write(f'setrl r19,#{kernel_n_api2}    //channel number\n')
        fid1.write(f'iowr bw={o_precision_api2 * 8}bit,ch3=1,ch2=1,ch1=1,ch0=1\n')
        if (bias_api2 or shift_per_ch_en_api2) and bias_in_flash_api2:
            fid1.write('init start-master0,start-pe,start-iowr,start-busrd\n')
            fid1.write('wait master0,pe,iowr,busrd\n')
        else:
            fid1.write('init start-master0,start-pe,start-iowr\n')
            fid1.write('wait master0,pe,iowr\n')
        
        # ==================== API3 Feature Map Loading ====================
        fid1.write('//================================================\n')
        fid1.write('//load api3 feature map\n')
        fid1.write('//================================================\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3,hub\n')
        fid1.write('//connect ----------------------------------------\n')
        if ahb_en_api3:
            fid1.write('mnts sel=slv,din=bs\n')
        else:
            fid1.write('mnts sel=iord,ch0=m1\n')
            fid1.write('mnts sel=mas1,p0=iord0\n')
            fid1.write('mnts sel=slv,din=m1\n')
        fid1.write('mnts sel=mem,wr=on\n')
        fid1.write('//master1/busrd -----------------------------------------\n')
        # fid1.write(f'setr  r8, #{o_addr_api1}\n')
        fid1.write(f'ldro r8, r0, #16\n')
        fid1.write(f'setr  r9, #{infmap_w_api3}\n')
        fid1.write(f'setr  r10, #{infmap_w_api3 * infmap_h_1st_api3}\n')
        fid1.write(f'setrl r13, #{infmap_h_1st_api3}\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __input_h_branch30_end\n')
        fid1.write(f'setr  r10, #{infmap_w_api3 * infmap_h_last_api3}\n')
        fid1.write(f'setrl r13, #{infmap_h_last_api3}\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __input_h_branch30_end\n')
        fid1.write(f'setr  r10, #{infmap_w_api3 * infmap_h_api3}\n')
        fid1.write(f'setrl r13, #{infmap_h_api3}\n')
        fid1.write('__input_h_branch30_end:\n')
        fid1.write(f'setrh r13, #{infmap_c_api3}\n')
        if ahb_en_api3:
            fid1.write(f'setrl r12, #{infmap_w_api3}\n')
            fid1.write('ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n')
        else:
            fid1.write('setrl r14, #1\n')
            fid1.write(f'setrl r12, #{math.ceil(infmap_w_api3/32)}\n')
            fid1.write('ares mode=master1,io=0,idle=0,extend=0,step=32\n')
        fid1.write('//slave -------------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        fid1.write(f'setrl r18,#{infmap_w_api3}     //W[15: 0]\n')
        fid1.write(f'setrh r18,#{infmap_h_1st_api3}     //H[15: 0]\n')
        fid1.write(f'cmp r7, #{loop_num}\n')
        fid1.write('beq __input_h_branch31_end\n')
        fid1.write(f'setrh r18,#{infmap_h_last_api3}     //H[15: 0]\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __input_h_branch31_end\n')
        fid1.write(f'setrh r18,#{infmap_h_api3}     //H[15: 0]\n')
        fid1.write('__input_h_branch31_end:\n')
        fid1.write(f'setrl r19,#{infmap_c_api3}     //C[15: 0]\n')
        fid1.write('setrh r20,#1024   //grp_oft_addr1[15: 0]\n')
        fid1.write('setrl r21,#2048   //grp_oft_addr2[15: 0]\n')
        fid1.write('setrh r21,#3072   //grp_oft_addr3[15: 0]\n')
        fid1.write(f'dstm0 slave0,mode=rotate,blk=0,format=0,precision=0,stride={stride_w_api3//2}\n')
        if ahb_en_api3:
            fid1.write('dstm0 slave0,inband=128bit\n')
            fid1.write('dstm0 slave0,outband=512bit\n')
            fid1.write('init start-busrd,start-slave0\n')
            fid1.write('wait busrd,slave0\n')
        else:
            fid1.write('dstm0 slave0,inband=256bit\n')
            fid1.write('dstm0 slave0,outband=512bit\n')
            fid1.write('init start-master1,start-slave0\n')
            fid1.write('wait master1,slave0\n')
        
        # ==================== API3 Calculation ====================
        fid1.write('//================================================\n')
        fid1.write('//api3 Calculation\n')
        fid1.write('//================================================\n')
        if bias_api3 or shift_per_ch_en_api3:
            if bias_in_flash_api3:
                fid1.write('mnts sel=mas0,p0=mem,p1=mem,p2=bs\n')
                fid1.write('mnts sel=bs,rd=on\n')
            else:
                fid1.write('mnts sel=iord,ch0=m0p2\n')
                fid1.write('mnts sel=mas0,p0=mem,p1=mem,p2=iord0\n')
        else:
            fid1.write('mnts sel=mas0,p0=mem,p1=mem\n')
        fid1.write('mnts sel=mem,rd0=on,rd1=on\n')
        fid1.write('mnts sel=pe,row=m0l,col=m0h\n')
        fid1.write('mnts sel=iowr,din=pe\n')
        
        if bias_api3 or shift_per_ch_en_api3:
            fid1.write('ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=0,reset=0,mode=0,en=1\n')
        
        # API3 Master Configuration (similar to API1 but with API3 parameters)
        fid1.write('////master ------------------------------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        
        kw_padd_l_ext_api3 = (stride_w_api3 - (paddin_wl_api3 % stride_w_api3)) % stride_w_api3
        if math.ceil((kernel_w_api3 + kw_padd_l_ext_api3) / (stride_w_api3 * 8)) == math.ceil((paddin_wl_api3 + kw_padd_l_ext_api3) / (8 * stride_w_api3)):
            w_padd_l_ext_api3 = math.ceil(paddin_wl_api3 / (8 * stride_w_api3)) - 1
            w_padd_mask_api3 = 0
        else:
            w_padd_l_ext_api3 = math.ceil(paddin_wl_api3 / (8 * stride_w_api3))
            w_padd_mask_api3 = 1 if (paddin_wl_api3 + kw_padd_l_ext_api3) % (8 * stride_w_api3) != 0 else 0
        
        paddin_wl_nor_api3 = paddin_wl_api3 + kw_padd_l_ext_api3
        kernel_w_nor_api3 = kernel_w_api3 + kw_padd_l_ext_api3
        
        if infmap_w_api3 % (8 * stride_w_api3) == 0:
            iw_remainder_api3 = 8 * stride_w_api3
        else:
            iw_remainder_api3 = infmap_w_api3 % (8 * stride_w_api3)
        
        if kernel_w_nor_api3 % (8 * stride_w_api3) == 0:
            kw_remainder_api3 = 8 * stride_w_api3
        else:
            kw_remainder_api3 = kernel_w_nor_api3 % (8 * stride_w_api3)
        
        paddin_wr_nor_api3 = oufmap_w_api3 * stride_w_api3 + kernel_w_api3 - stride_w_api3 - infmap_w_api3 - paddin_wl_api3
        
        if iw_remainder_api3 + paddin_wr_nor_api3 > kw_remainder_api3:
            w_padd_r_ext_api3 = math.ceil((iw_remainder_api3 + paddin_wr_nor_api3 - kw_remainder_api3) / (8 * stride_w_api3))
        else:
            w_padd_r_ext_api3 = 0
        
        paddin_hb_real_1st_api3 = (oufmap_h_api3 - 1) * stride_h_api3 + kernel_h_api3 - paddin_ht_api3 - infmap_h_1st_api3
        paddin_hb_real_api3 = (oufmap_h_api3 - 1) * stride_h_api3 + kernel_h_api3 - infmap_h_api3
        paddin_hb_real_last_api3 = (oufmap_h_api3 - 1) * stride_h_api3 + kernel_h_api3 - infmap_h_last_api3
        
        c_map_cnt0_api3 = math.ceil(infmap_c_api3 / 8)
        xc_map_cnt1_api3 = 0
        kw_map_cnt2_api3 = kernel_w_api3 + kw_padd_l_ext_api3
        xkw_map_cnt3_api3 = 4
        kh_map_cnt4_api3 = kernel_h_api3
        xkh_map_cnt5_api3 = 1
        w_map_cnt6_api3 = math.ceil((oufmap_w_api3 - 1 - math.ceil(paddin_wl_api3 / stride_w_api3)) / 8) + 1 + w_padd_l_ext_api3
        xw_map_cnt7_api3 = 1
        h_map_cnt8_api3 = oufmap_h_api3
        xh_map_cnt9_api3 = 16
        g_map_cnt10_api3 = math.ceil(kernel_n_api3 / 4)
        xg_map_cnt11_api3 = 0
        c_stride_inf_api3 = 1
        c_stride_ker_api3 = 1
        kw_stride_inf_api3 = math.ceil(infmap_c_api3 / 8)
        kw_stride_ker_api3 = math.ceil(infmap_c_api3 / 8)
        kh_stride_inf_api3 = math.ceil(infmap_c_api3 / 8) * math.ceil(infmap_w_api3 / 8 / stride_w_api3) * stride_w_api3
        kh_stride_ker_api3 = math.ceil(infmap_c_api3 / 8) * kernel_w_api3
        w_stride_inf_api3 = math.ceil(infmap_c_api3 / 8) * stride_w_api3
        w_stride_ker_api3 = 0
        h_stride_inf_api3 = math.ceil(infmap_c_api3 / 8) * math.ceil(infmap_w_api3 / 8 / stride_w_api3) * stride_w_api3 * stride_h_api3
        h_stride_ker_api3 = 0
        g_stride_inf_api3 = 0
        g_stride_ker_api3 = kernel_w_api3 * kernel_h_api3 * math.ceil(infmap_c_api3 / 8)
        
        if w_padd_l_ext_api3 == 0 and paddin_ht_api3 == 0:
            inf_base_addr_1st_api3 = 0
        else:
            inf_base_addr_1st_api3 = 2**32 - w_padd_l_ext_api3 * math.ceil(infmap_c_api3 / 8) * stride_w_api3 - paddin_ht_api3 * kh_stride_inf_api3
        
        if w_padd_l_ext_api3 == 0:
            inf_base_addr_api3 = 0
        else:
            inf_base_addr_api3 = 2**32 - w_padd_l_ext_api3 * math.ceil(infmap_c_api3 / 8) * stride_w_api3
        
        if kw_padd_l_ext_api3 == 0:
            ker_base_addr_api3 = 0
        else:
            ker_base_addr_api3 = 2**32 - kw_padd_l_ext_api3 * math.ceil(infmap_c_api3 / 8)
        
        # Write API3 master configuration
        fid1.write(f'setrl r8, #{c_map_cnt0_api3}   //S+T\n')
        fid1.write(f'setrh r8, #{xc_map_cnt1_api3}   //S+T\n')
        fid1.write(f'setrl r9, #{kh_map_cnt4_api3}   //R+W\n')
        fid1.write(f'setrh r9, #{xkh_map_cnt5_api3}   //R+W\n')
        fid1.write('ares mode=master0,sel=select0,chs[1111],sel_row0,cmc[01000100],ces[00]\n')
        fid1.write(f'setrl r8, #{kw_map_cnt2_api3}   //S+T\n')
        fid1.write(f'setrh r8, #{xkw_map_cnt3_api3}   //S+T\n')
        fid1.write(f'setrl r9, #{w_map_cnt6_api3}   //R+W\n')
        fid1.write(f'setrh r9, #{xw_map_cnt7_api3}   //R+W\n')
        fid1.write('ares mode=master0,sel=select0,chs[1111],sel_row1,cmc[01000100],ces[00]\n')
        fid1.write(f'setrl r8, #{h_map_cnt8_api3}   //S+T\n')
        fid1.write(f'setrh r8, #{xh_map_cnt9_api3}   //S+T\n')
        fid1.write(f'setrl r9, #{g_map_cnt10_api3}   //R+W\n')
        fid1.write(f'setrh r9, #{xg_map_cnt11_api3}   //R+W\n')
        fid1.write('ares mode=master0,sel=select0,chs[1111],sel_row2,cmc[01000100],ces[00]\n')
        fid1.write('ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line1,elf[0001],efcs[10101010]\n')
        fid1.write('ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line3,elf[0001],efcs[10101010]\n')
        
        # API3 infmap P1 address
        fid1.write(f'setrl r10,#{c_stride_inf_api3}\n')
        fid1.write(f'setrl r11,#{kh_stride_inf_api3}\n')
        fid1.write(f'setrl r12,#{kw_stride_inf_api3}\n')
        fid1.write(f'setrl r13,#{w_stride_inf_api3}\n')
        fid1.write('setrl r19,#3     //P1-lensel\n')
        fid1.write(f'setrl r20,#{(0 + inf_base_addr_1st_api3 % 2**16) % 2**16}     //P10-BASEADDR\n')
        fid1.write(f'setrh r20,#{(1024 + inf_base_addr_1st_api3 % 2**16) % 2**16}     //P11-BASEADDR\n')
        fid1.write(f'setrl r21,#{(2048 + inf_base_addr_1st_api3 % 2**16) % 2**16}     //P12-BASEADDR\n')
        fid1.write(f'setrh r21,#{(3072 + inf_base_addr_1st_api3 % 2**16) % 2**16}     //P13-BASEADDR\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __inf_base_addr32_end\n')
        fid1.write(f'setrl r20,#{(0 + inf_base_addr_api3 % 2**16) % 2**16}     //P10-BASEADDR\n')
        fid1.write(f'setrh r20,#{(1024 + inf_base_addr_api3 % 2**16) % 2**16}     //P11-BASEADDR\n')
        fid1.write(f'setrl r21,#{(2048 + inf_base_addr_api3 % 2**16) % 2**16}     //P12-BASEADDR\n')
        fid1.write(f'setrh r21,#{(3072 + inf_base_addr_api3 % 2**16) % 2**16}     //P13-BASEADDR\n')
        fid1.write('__inf_base_addr32_end:\n')
        fid1.write('ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[01010101]\n')
        fid1.write(f'setrl r10,#{h_stride_inf_api3}\n')
        fid1.write(f'setrl r11,#{g_stride_inf_api3}\n')
        fid1.write('ares mode=master0,sel=select2,sel_port1,sel_high8,sel_master_over0,eac[0000],cas[00000101]\n')
        
        # API3 infmap P0 address
        fid1.write(f'setrl r10,#{c_stride_ker_api3}\n')
        fid1.write(f'setrl r11,#{kh_stride_ker_api3}\n')
        fid1.write(f'setrl r12,#{kw_stride_ker_api3}\n')
        fid1.write(f'setrl r13,#{w_stride_ker_api3}\n')
        fid1.write('setrl r19,#2     //P0-lensel\n')
        fid1.write(f'setrl r20,#{(4096 + kernel_oaddr_api3_incr + ker_base_addr_api3 % 2**16) % 2**16}     //P00-BASEADDR\n')
        fid1.write(f'setrh r20,#{(6144 + kernel_oaddr_api3_incr + ker_base_addr_api3 % 2**16) % 2**16}     //P01-BASEADDR\n')
        fid1.write('ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over10,eac[0000],cas[01010101]\n')
        fid1.write(f'setrl r10,#{h_stride_ker_api3}\n')
        fid1.write(f'setrl r11,#{g_stride_ker_api3}\n')
        # fid1.write(f'setr  r14,#{bias_addr_api3}   //P0-BASEADDR\n')
        fid1.write(f'ldro r14, r0, #12\n')
        fid1.write(f'add r14, #{(kernel_n_api1 + kernel_n_api2) * 4}\n')

        fid1.write(f'setrl r17,#{1 + bias_api3 * 2**13 + shift_per_ch_en_api3 * 2**15}\n')
        fid1.write('setrh r17,#788     //P0P1 read from lm\n')
        fid1.write(f'setrl r18,#{kernel_w_nor_api3 + int(math.log2(stride_w_api3)) * 2**4 + int(math.log2(stride_h_api3)) * 2**6 + paddin_wl_nor_api3 * 2**8 + paddin_ht_api3 * 2**12}\n')
        fid1.write(f'setrh r18,#{(kernel_h_api3 - paddin_hb_real_1st_api3 - 1) * 2**2 + w_padd_l_ext_api3 * 2**8 + w_padd_r_ext_api3 * 2**10 + kw_padd_l_ext_api3 * 2**13 + w_padd_mask_api3 * 2**15}\n')
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('beq __input_h_branch33_end\n')
        fid1.write(f'setrl r18,#{kernel_w_nor_api3 + int(math.log2(stride_w_api3)) * 2**4 + int(math.log2(stride_h_api3)) * 2**6 + paddin_wl_nor_api3 * 2**8}\n')
        fid1.write(f'setrh r18,#{(kernel_h_api3 - paddin_hb_real_last_api3 - 1) * 2**2 + w_padd_l_ext_api3 * 2**8 + w_padd_r_ext_api3 * 2**10 + kw_padd_l_ext_api3 * 2**13 + w_padd_mask_api3 * 2**15}\n')
        fid1.write('cmp r7,#1\n')
        fid1.write('beq __input_h_branch33_end\n')
        fid1.write(f'setrl r18,#{kernel_w_nor_api3 + int(math.log2(stride_w_api3)) * 2**4 + int(math.log2(stride_h_api3)) * 2**6 + paddin_wl_nor_api3 * 2**8}\n')
        fid1.write(f'setrh r18,#{(kernel_h_api3 - paddin_hb_real_api3 - 1) * 2**2 + w_padd_l_ext_api3 * 2**8 + w_padd_r_ext_api3 * 2**10 + kw_padd_l_ext_api3 * 2**13 + w_padd_mask_api3 * 2**15}\n')
        fid1.write('__input_h_branch33_end:\n')
        fid1.write('ares mode=master0,sel=select2,sel_port0,sel_high8,sel_master_over10,eac[0000],cas[00000101]\n')
        
        fid1.write(f'setrl r15,#{1 * 16 + 2 * 4 + 1}\n')
        fid1.write('ares mode=master0,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour4,sel_dp1\n')
        fid1.write(f'setrh r16,#{(int(math.log2(stride_w_api3)) + 2) * 2**8 + 2 + 32}\n')
        if stride_w_api3 != 1:
            fid1.write('ares mode=master0,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour4,sel_dp1\n')
        else:
            fid1.write('ares mode=master0,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour4,sel_dp1\n')
        fid1.write('setrl r16,#0x0000\n')
        fid1.write('ares mode=master0,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour4,sel_dp0\n')
        
        # API3 PE configuration
        fid1.write('//------------------ pe config -------------------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        fid1.write(f'setrl r8,  #0x{relux_param_api3:x}\n')
        fid1.write(f'setr  r21, #0x{ow_num_api3 * 2**16 + ow_last_msk_api3 * 2**8 + ow_1st_msk_api3:x}\n')
        
        fid1.write(f'ldro r23, r0, #28\n')
        # fid1.write(f'setrl r23, #0x{cnn_shift_total_api3:x}       // SHIFT_VALUE\n')
        fid1.write(f'setrh r23, #0x201{shift_per_ch_en_api3 * 3:x}    // SHIFT_MODE\n')

        fid1.write('setrl r24, #0x00FF     // MMAC0\n')
        fid1.write('setrh r24, #0x00FF     // MMAC1\n')
        fid1.write('setrl r25, #0x00FF     // MMAC2\n')
        fid1.write('setrh r25, #0x00FF     // MMAC3\n')
        fid1.write(f'setrl r26, #0x0{relux_api3:x}84    // SIGN_DET\n')
        fid1.write(f'setrh r26, #0x00{int(math.log2(o_precision_api3)) - 3:x}2    // OUTPUT FORMAT\n')
        fid1.write(f'setr  r27, #{math.ceil(infmap_c_api3/8) * kernel_h_api3 - 1}         // INTEGR LENGTH\n')
        fid1.write(f'dprc  intgnet=1,comshift=3,outlayer=0,intgnet-mode=1,outlayer-mode={5 - int(math.log2(o_precision_api3))}\n')
        
        # API3 IOW configuration
        fid1.write('//---------------- iow config -----------------\n')
        fid1.write('rst sel=reset,regtab1,regtab2,regtab3\n')
        fid1.write('mov  r20,r4\n')
        fid1.write(f'setr  r18,#{oufmap_w_api3 * oufmap_h_api3 * o_precision_api3 / 8}    //channel length\n')
        fid1.write(f'setrl r19,#{kernel_n_api3}    //channel number\n')
        fid1.write(f'setr  r21,#{oufmap_w_api3 * oufmap_h_all * o_precision_api3 / 8}    //interval\n')
        fid1.write(f'iowr bw={o_precision_api3 * 8}bit,ch3=1,ch2=1,ch1=1,ch0=1\n')
        if (bias_api3 or shift_per_ch_en_api3) and bias_in_flash_api3:
            fid1.write('init start-master0,start-pe,start-iowr,start-busrd\n')
            fid1.write('wait master0,pe,iowr,busrd\n')
        else:
            fid1.write('init start-master0,start-pe,start-iowr\n')
            fid1.write('wait master0,pe,iowr\n')
        
        # ==================== Loop Control ====================
        fid1.write(f'cmp r7,#{loop_num}\n')
        fid1.write('bne __input_addr_branch_start\n')
        fid1.write('add r1,r2\n')
        fid1.write('b   __input_addr_branch_end\n')
        fid1.write('__input_addr_branch_start:\n')
        fid1.write('add r1,r3\n')
        fid1.write('__input_addr_branch_end:\n')
        fid1.write('add r4,r5\n')
        fid1.write('sub r7,#1\n')
        fid1.write('cmp r7,#0\n')
        fid1.write('bgt __loop_load_feature\n')
        # fid1.write('wait interrupt\n')
        fid1.write('mov r0, #0\n')
        fid1.write('b lr\n')

if __name__ == "__main__":
    body_detection_layer123_new()
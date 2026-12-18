function vector_maxmin_v4(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_addr      = 634 ;
i_num       = 803;

o_addr      = 20957;

act_type    = {'min','max'};% 'max'  'min'
id          = 2;

i_precision = 32;

%case_name = act_type{id};

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
intval=0;
%com_shift = cfg_shift+64*cfg_shift_type;
length = i_num

switch(i_precision)
    case  8
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('9999');
        fdthr_mode  = 1;
        adder1_ext  = 1;
        mmac0       = hex2dec('005A');
        mmac1       = hex2dec('005A');
        mmac2       = hex2dec('005A');
        mmac3       = hex2dec('005A');
        rshift_mode = 0;
        max_dtype   = 0;
        %buff_selc   = 0;
    case 16
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('8888');
        fdthr_mode  = 2;
        adder1_ext  = 0;
        mmac0       = hex2dec('0041');
        mmac1       = hex2dec('0041');
        mmac2       = hex2dec('0041');
        mmac3       = hex2dec('0041');
        rshift_mode = 1;
        max_dtype   = 1;
        %buff_selc   = 0;
    case 32
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('4444');
        fdthr_mode  = 2;
        adder1_ext  = 0;
        mmac0       = hex2dec('0C14');
        mmac1       = hex2dec('0C14');
        mmac2       = hex2dec('0C14');
        mmac3       = hex2dec('0C14');
        rshift_mode = 2;
        max_dtype   = 2;
        %buff_selc   = 1;
end

switch (act_type)
     case 'max'
         maxmin_sel = 0;
     case 'min'
         maxmin_sel = 1;
end

if(i_precision==32)
    inband    = 128;
    intr_band = 128;
    stage_max = 3;
    inbandw   = 2;
    saddr     = 16;
else
    inband    = 256;
    intr_band = 512;
    stage_max = 15;
    inbandw   = 1;
    saddr     = 32;
end
in_num      =  ceil(length * i_precision /inband);    %modify 64 bandwidth to 256
in_mask     =   mod(length * i_precision, inband)/8;
integr_len  =  ceil(length * i_precision /intr_band)-1;
block_num   = floor(length * i_precision /intr_band);
group_num   =  ceil(length * i_precision /32);
if(block_num>=1)
    adder_stage = stage_max; 
else
    adder_stage = group_num-1; 
end
%offsa_hex = dec2hex((cfg_offset_a<0)*2^32+cfg_offset_a)
%if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_sub'))
%    l1_pre_en   = 1;
%else
%    l1_pre_en   = 0;
%end

%%%%  recombine cnt0,cnt1,cnt2,cnt3 max value  %%%%
%r8_value_low  = mod(in_num,256)+mod(intval,256)*2^8;
%r9_value_low  = floor(in_num/256)+floor(intval/256)*2^8;
cnt0_value = in_num;
cnt1_value = intval;


%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%
%fid1= fopen('../../assembler/test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
%fprintf(fid1,'rst sel=reset,master0,pecore,regtab0,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1,'rst sel=reset,hub,regtab1,regtab2,regtab3,pecore\n');
% src1/scale_a/src2/scale_b/dst/size/(in_dtype,ou_dtype,shift,api_type)
fprintf(fid1,'ldm  r0, {r0-r6}\n');
fprintf(fid1,'mov r1, r5 \n');
fprintf(fid1,'andl r1, #0xFF00 \n');
fprintf(fid1,'mov r2, r1 \n');
fprintf(fid1,'mov r3, r1 \n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #1 \n');
fprintf(fid1,'beq __init_int8_branch \n');
fprintf(fid1,'cmp r7, #2 \n');
fprintf(fid1,'beq __init_int16_branch \n');

fprintf(fid1,'add r1, #0x300 \n');
fprintf(fid1,'lsr r1, #10 \n');
fprintf(fid1,'setrh r1, #16 \n');%r1= saddr:in_num
fprintf(fid1,'lsr r3, #10 \n');
fprintf(fid1,'cmp r3, #1 \n');%r3=block_num
fprintf(fid1,'bge #6 \n');
fprintf(fid1,'sub r2, #0x100 \n');
fprintf(fid1,'andl r2, #0xF00 \n');
fprintf(fid1,'setrl r7, #0x00a0 \n');
fprintf(fid1,'orrl r2, r7 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrl r2, #0x03a0 \n');%r2 = (0,adder_stage,rshift_mode+max_dtype*4,0)
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0x300 \n');
fprintf(fid1,'lsr r7, #6 \n');
fprintf(fid1,'movh r2, r7 \n');%r2_h = in_mask
fprintf(fid1,'setrl r3, #0x5080 \n');%r3_l = (5,0,inbandw*4,0)
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x0 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrh r3, #0xa022 \n');%r3_h = (fdthr_mode+adder1_ext*4+8,0,maxmin_sel*8+2,2)
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrh r3, #0xa0a2 \n');%r3_h = (fdthr_mode+adder1_ext*4+8,0,maxmin_sel*8+2,2)
fprintf(fid1,'b __init_brach_end \n');

fprintf(fid1,'__init_int8_branch: \n');
fprintf(fid1,'add r1, #0x1f00 \n');
fprintf(fid1,'lsr r1, #13 \n');
fprintf(fid1,'setrh r1, #32 \n');%r1= saddr:in_num
fprintf(fid1,'lsr r3, #14 \n');
fprintf(fid1,'cmp r3, #1 \n');%r3=block_num
fprintf(fid1,'bge #8 \n');
fprintf(fid1,'add r2, #0x300 \n');
fprintf(fid1,'lsr r2, #2 \n');
fprintf(fid1,'sub r2, #0x100 \n');
fprintf(fid1,'andl r2, #0xF00 \n');
fprintf(fid1,'setrl r7, #0x0000 \n');
fprintf(fid1,'orrl r2, r7 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrl r2, #0x0F00 \n');%r2 = (0,adder_stage,rshift_mode+max_dtype*4,0)
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0x1F00 \n');
fprintf(fid1,'lsr r7, #8 \n');
fprintf(fid1,'movh r2, r7 \n');%r2_h = in_mask
fprintf(fid1,'setrl r3, #0x5040 \n');%r3_l = (5,0,inbandw*4,0)
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x0 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrh r3, #0xd022 \n');%r3_h = (fdthr_mode+adder1_ext*4+8,0,maxmin_sel*8+2,2)
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrh r3, #0xd0a2 \n');%r3_h = (fdthr_mode+adder1_ext*4+8,0,maxmin_sel*8+2,2)
fprintf(fid1,'b __init_brach_end \n');

fprintf(fid1,'__init_int16_branch: \n');
fprintf(fid1,'add r1, #0xf00 \n')
fprintf(fid1,'lsr r1, #12 \n');
fprintf(fid1,'setrh r1, #32 \n');%r1= saddr:in_num
fprintf(fid1,'lsr r3, #13 \n');
fprintf(fid1,'cmp r3, #1 \n');%r3=block_num
fprintf(fid1,'bge #8 \n');
fprintf(fid1,'add r2, #0x100 \n');
fprintf(fid1,'lsr r2, #1 \n');
fprintf(fid1,'sub r2, #0x100 \n');
fprintf(fid1,'andl r2, #0xF00 \n');
fprintf(fid1,'setrl r7, #0x0050 \n');
fprintf(fid1,'orrl r2, r7 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrl r2, #0x0F50 \n');%r2_l = (0,adder_stage,rshift_mode+max_dtype*4,0)
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0xF00 \n');
fprintf(fid1,'lsr r7, #7 \n');
fprintf(fid1,'movh r2, r7 \n');%r2_h = in_masks
fprintf(fid1,'setrl r3, #0x5040 \n');%r3_l = (5,0,inbandw*4,0)
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x0 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrh r3, #0xa022 \n');%r3_h = (fdthr_mode+adder1_ext*4+8,0,maxmin_sel*8+2,2)
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrh r3, #0xa0a2 \n');%r3_h = (fdthr_mode+adder1_ext*4+8,0,maxmin_sel*8+2,2)
fprintf(fid1,'b __init_brach_end \n');

fprintf(fid1,'__init_brach_end: \n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p1\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=iord1\n');
fprintf(fid1,'mnts sel=pe,row=m0h,col=m0l\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');

fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
fprintf(fid1,'movl r8, r1 \n');
%fprintf(fid1,'setrl r10,#%d   //SADDR\n',saddr);
fprintf(fid1,'mov r7, r1 \n');
fprintf(fid1,'lsr r7, #16 \n');
fprintf(fid1,'movl r10, r7 \n');

%fprintf(fid1,'setrl r20,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
%fprintf(fid1,'setrh r20,#%d                \n',floor(i_addr/2^16));
fprintf(fid1, 'mov r20, r0 \n');
fprintf(fid1, 'andm r20, #0x7fff\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%switch (i_precision)
%	case 8
%		if(maxmin_sel==1)
%			fprintf(fid1,'setrl r8,  #0x7f7f   //S\n');
%			fprintf(fid1,'setrh r8,  #0x7f7f   //S\n');
%		else
%			fprintf(fid1,'setrl r8,  #0x8080   //S\n');
%			fprintf(fid1,'setrh r8,  #0x8080   //S\n');
%		end
%   case 16 
%		if(maxmin_sel==1)
%			fprintf(fid1,'setrl r8,  #0x7fff   //S\n');
%			fprintf(fid1,'setrh r8,  #0x7fff   //S\n');
%		else
%			fprintf(fid1,'setrl r8,  #0x8000   //S\n');
%			fprintf(fid1,'setrh r8,  #0x8000   //S\n');
%		end
%	case 32
%		if(maxmin_sel==1)
%			fprintf(fid1,'setrl r8,  #0xffff   //S\n');
%			fprintf(fid1,'setrh r8,  #0x7fff   //S\n');
%		else
%			fprintf(fid1,'setrl r8,  #0x0000   //S\n');
%			fprintf(fid1,'setrh r8,  #0x8000   //S\n');
%		end
%end

fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFFFF \n');
fprintf(fid1,'cmp r7, #0x001 \n');
fprintf(fid1,'beq #11 \n');
fprintf(fid1,'cmp r7, #0x101 \n');
fprintf(fid1,'beq #12 \n');
fprintf(fid1,'cmp r7, #0x002 \n');
fprintf(fid1,'beq #13 \n');
fprintf(fid1,'cmp r7, #0x102 \n');
fprintf(fid1,'beq #14 \n');
fprintf(fid1,'cmp r7, #0x003 \n');
fprintf(fid1,'beq #15 \n');
fprintf(fid1,'cmp r7, #0x103 \n');
fprintf(fid1,'beq #16 \n');
fprintf(fid1,'setrl r8,  #0x7f7f   //S\n');
fprintf(fid1,'setrh r8,  #0x7f7f   //S\n');
fprintf(fid1,'b __master_config_end \n');
fprintf(fid1,'setrl r8,  #0x8080   //S\n');
fprintf(fid1,'setrh r8,  #0x8080   //S\n');
fprintf(fid1,'b __master_config_end \n');
fprintf(fid1,'setrl r8,  #0x7fff   //S\n');
fprintf(fid1,'setrh r8,  #0x7fff   //S\n');
fprintf(fid1,'b __master_config_end \n');
fprintf(fid1,'setrl r8,  #0x8000   //S\n');
fprintf(fid1,'setrh r8,  #0x8000   //S\n');
fprintf(fid1,'b __master_config_end \n');
fprintf(fid1,'setrl r8,  #0xffff   //S\n');
fprintf(fid1,'setrh r8,  #0x7fff   //S\n');
fprintf(fid1,'b __master_config_end \n');
fprintf(fid1,'setrl r8,  #0x0000   //S\n');
fprintf(fid1,'setrh r8,  #0x8000   //S\n');
fprintf(fid1,'b __master_config_end \n');
fprintf(fid1,'__master_config_end: \n');
%fprintf(fid1,'setrl r15,#%d                \n',mod(in_mask*2^12,2^16));
%fprintf(fid1,'setrh r15,#%d                \n',2^4+floor(in_mask*2^12/2^16));
fprintf(fid1,'mov r15, r2 \n');
fprintf(fid1,'lsr r15, #16 \n');
fprintf(fid1,'lsl r15, #12 \n');
fprintf(fid1,'setrh r7, #0x10 \n');
fprintf(fid1,'setrl r7, #0x00 \n');
fprintf(fid1,'add r15, r7 \n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');

fprintf(fid1,'//-------------- pe config ---------------\n');

%fprintf(fid1,'setrl r22, #0x%x       // SIGN_SELC \n',sign_selc);
%fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
%fprintf(fid1,'setrh r23, #0x0%x%x0   // SHIFT_MODE\n',adder_stage,rshift_mode+max_dtype*4);
%fprintf(fid1,'setrl r23, #0x0000     // SHIFT_VALUE\n');
%fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
%fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
%fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
%fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
%fprintf(fid1,'setrl r26, #0x50%x0    // SIGN_DET\n',inbandw*4);
%fprintf(fid1,'setrh r26, #0x%x0%x2              \n',fdthr_mode+adder1_ext*4+8,maxmin_sel*8+2);
%fprintf(fid1,'setr  r27, #0x%x       // INTEGR LENGTH\n',integr_len);

fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0x01 \n');
fprintf(fid1,'beq __pe_config_int8 \n');
fprintf(fid1,'cmp r7, #0x02 \n');
fprintf(fid1,'beq __pe_config_int16 \n');

fprintf(fid1,'setrl r22, #0x0000 \n');
fprintf(fid1,'setrh r22, #0x4444 \n');
fprintf(fid1,'movh r23, r2 \n');
fprintf(fid1,'setrl r23, #0x0000     // SHIFT_VALUE\n');
fprintf(fid1,'setrl r24, #0x0C14       // MMAC0\n');%mmac0
fprintf(fid1,'setrh r24, #0x0C14       // MMAC1\n');%mmac1
fprintf(fid1,'setrl r25, #0x0C14       // MMAC2\n');%mmac2
fprintf(fid1,'setrh r25, #0x0C14       // MMAC3\n');%mmac3
fprintf(fid1,'mov r26, r3 \n');
fprintf(fid1,'mov r27, r5 \n');%integr_len  =  ceil(length / 4)-1;
fprintf(fid1,'add r27, #0x300 \n');
fprintf(fid1,'lsr r27, #10 \n');
fprintf(fid1,'sub r27, #1 \n');
fprintf(fid1,'b __pe_config_end \n');

fprintf(fid1,'__pe_config_int8: \n');
fprintf(fid1,'setrl r22, #0x0000 \n');
fprintf(fid1,'setrh r22, #0x9999 \n');
fprintf(fid1,'movh r23, r2 \n');
fprintf(fid1,'setrl r23, #0x0000     // SHIFT_VALUE\n');
fprintf(fid1,'setrl r24, #0x005A       // MMAC0\n');%mmac0
fprintf(fid1,'setrh r24, #0x005A       // MMAC1\n');%mmac1
fprintf(fid1,'setrl r25, #0x005A       // MMAC2\n');%mmac2
fprintf(fid1,'setrh r25, #0x005A       // MMAC3\n');%mmac3
fprintf(fid1,'mov r26, r3 \n');
fprintf(fid1,'mov r27, r5 \n');%integr_len  =  ceil(length / 64)-1;
fprintf(fid1,'add r27, #0x3f00 \n');
fprintf(fid1,'lsr r27, #14 \n');
fprintf(fid1,'sub r27, #1 \n');
fprintf(fid1,'b __pe_config_end \n');

fprintf(fid1,'__pe_config_int16: \n');
fprintf(fid1,'setrl r22, #0x0000 \n');
fprintf(fid1,'setrh r22, #0x8888 \n');
fprintf(fid1,'movh r23, r2 \n');
fprintf(fid1,'setrl r23, #0x0000     // SHIFT_VALUE\n');
fprintf(fid1,'setrl r24, #0x0041       // MMAC0\n');%mmac0
fprintf(fid1,'setrh r24, #0x0041       // MMAC1\n');%mmac1
fprintf(fid1,'setrl r25, #0x0041       // MMAC2\n');%mmac2
fprintf(fid1,'setrh r25, #0x0041       // MMAC3\n');%mmac3
fprintf(fid1,'mov r26, r3 \n');
fprintf(fid1,'mov r27, r5 \n');%integr_len  =  ceil(length / 32)-1;
fprintf(fid1,'add r27, #0x1f00 \n');
fprintf(fid1,'lsr r27, #13 \n');
fprintf(fid1,'sub r27, #1 \n');
fprintf(fid1,'b __pe_config_end \n');

fprintf(fid1,'__pe_config_end: \n');
fprintf(fid1,'dprc  intgnet=3,comshift=2,outlayer=1,intgnet-mode=5,outlayer-mode=0\n');

fprintf(fid1,'//-------------- iowr config -----------------\n');

%fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
%fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid1,'mov r20, r4 \n');
fprintf(fid1,'setrl r18,#%d   //channel length low  16bit\n',8);
fprintf(fid1,'setrh r18,#%d   //channel length high 16bit\n',0);
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',64);
fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,master0\n');
%fprintf(fid1,'wait interrupt\n');
%fprintf(fid1,'mov r0, #0\n');
%fprintf(fid1,'bl lr\n');

fprintf(fid1,'mov r7,r0\n');
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');

fclose(fid1);
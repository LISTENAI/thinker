function vector_operator_param1(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_precision    = 32;%r6[0:7]
o_precision    = 32;%r[8:15]
i_addr_p0      = 0;%r0
i_addr_p1      = 16;%r2
o_addr         = 1024;%r4
cfg_shift_type = 0;
cfg_shift      = 1;%r6[16:23]
cfg_size       = 35;%r5

cfg_check_type = {'vector_mul','vector_scale','vector_add','vector_sub','vector_offset','vector_mul_add'};%r6[24:31]

cfg_offset_a     = 66;%%r1
cfg_offset_b     = 66;%%r3

%%switch (cfg_check_type)
%%    case 'vector_mul'
%%        ou_data = floor((in_data_p0.*in_data_p1)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%    case 'vector_scale'
%%        ou_data = floor((in_data_p0.*cfg_offset_a)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%    case 'vector_add'
%%        ou_data = floor((in_data_p0+in_data_p1)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%    case 'vector_sub'
%%        ou_data = floor((in_data_p0-in_data_p1)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%    case 'vector_offset'
%%        ou_data = floor((in_data_p0+cfg_offset_a)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%    case 'vector_mul_add'
%%        ou_data = floor((in_data_p0*cfg_offset_a+in_data_p1*cfg_offset_b)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
in_num = ceil(cfg_size * i_precision /128);    %in_num <= 2^16-1
in_mask= mod (cfg_size * i_precision, 128)/8;
ou_num = cfg_size * o_precision/8;
 
if(i_precision==8)
    iow_bw=128*o_precision/i_precision;
else
    iow_bw=128*o_precision/i_precision;
end

if(i_precision==8)
    intval=1;
else
    intval=0;
end

com_shift = cfg_shift+64*cfg_shift_type;

switch(i_precision)
    case  8
        dp_c        = 0;
        dp_h        = 0;
        dp_w        = 0;
        sign_mode   = 0;
        phase_mode  = 0;
        inband_w    = 0;
        aux_mode    = 0;
        bs_l        = 1;
        bs_r        = 1;
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('2222');
        mmac0       = hex2dec('5442');
        mmac1       = hex2dec('5442');
        mmac2       = hex2dec('5442');
        mmac3       = hex2dec('5442');
        integr_len  = 0;
        if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_sub') || strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_mul_add'))
            phase_mode  = 1;
            aux_mode    = 1;
            integr_len  = 1;
            if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_offset'))
                alpha = 1+2^8+2^16+2^24; %0x1010101
                belta = 1+2^8+2^16+2^24; 
            else
                if(strcmp(cfg_check_type,'vector_sub'))
                  alpha = (2^8-1)*(1+2^8+2^16+2^24);%0xFFFFFFFF 
                  belta = 1+2^8+2^16+2^24;
                else
                    
                  if cfg_offset_b >= 0
                    alpha = cfg_offset_b*(1+2^8+2^16+2^24);
                  else
                    alpha = (2^8+cfg_offset_b)*(1+2^8+2^16+2^24);
                  end
                  
                  if cfg_offset_a >= 0
                    belta = cfg_offset_a*(1+2^8+2^16+2^24);
                  else
                    belta = (2^8+cfg_offset_a)*(1+2^8+2^16+2^24);
                  end
                  
                end 
            end
        end
        intg_net    = 2;
        intg_mode   = 4;
        cnt_t       = 0; 
        rshift_mode = 0;
        in_dtype    = 1;
        outp_mode   = 4-log2(o_precision);
    case 16
        dp_c        = 0;
        dp_h        = 0;
        dp_w        = 0;
        sign_mode   = 1;
        phase_mode  = 1;
        inband_w    = 0;
        aux_mode    = 0;
        bs_l        = 1;
        bs_r        = 1;
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('6262');
        mmac0       = hex2dec('5542');
        mmac1       = hex2dec('29C3');
        mmac2       = hex2dec('5542');
        mmac3       = hex2dec('29C3');
        integr_len  = 0;
        if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_sub') || strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_mul_add'))
            phase_mode  = 2;
            aux_mode    = 1;
            integr_len  = 1;
            if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_offset'))
                alpha = 1+2^16; 
                belta = 1+2^16; 
            else
                if(strcmp(cfg_check_type,'vector_sub'))
                  alpha = (2^16-1)*(1+2^16); 
                  belta = 1+2^16; 
                else
                    
                  if cfg_offset_b >= 0
                    alpha = cfg_offset_b*(1+2^16);
                  else
                    alpha = (2^16+cfg_offset_b)*(1+2^16);
                  end
                  
                  if cfg_offset_a >= 0
                    belta = cfg_offset_a*(1+2^16);
                  else
                    belta = (2^16+cfg_offset_a)*(1+2^16);
                  end
                    
                end
            end
        end
        intg_net    = 2;
        intg_mode   = 3;
        cnt_t       = 1; 
        rshift_mode = 1;
        in_dtype    = 2;
        outp_mode   = 5-log2(o_precision);
    case 32
        dp_c        = 0;
        dp_h        = 0;
        dp_w        = 0;
        sign_mode   = 2;
        phase_mode  = 1;
        inband_w    = 0;
        aux_mode    = 0;
        bs_l        = 1;
        bs_r        = 1;
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('4343');
        mmac0       = hex2dec('557E');
        mmac1       = hex2dec('29FF');
        mmac2       = hex2dec('557E');
        mmac3       = hex2dec('29FF');

        integr_len  = 0;
        if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_sub') || strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_mul_add'))
            phase_mode  = 2;
            aux_mode    = 1;
            integr_len  = 1;
            if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_offset'))
                alpha = 1; 
                belta = 1; 
            else
                if(strcmp(cfg_check_type,'vector_sub'))
                  alpha = 2^32-1; 
                  belta = 1; 
                else
                    
                  if cfg_offset_b >= 0
                    alpha = cfg_offset_b;
                  else
                    alpha = 2^32+cfg_offset_b;
                  end
                  
                  if cfg_offset_a >= 0
                    belta = cfg_offset_a;
                  else
                    belta = 2^32+cfg_offset_a;
                  end
                    
                end
            end
        end
        intg_net    = 2;
        intg_mode   = 2;
        cnt_t       = 1; 
        rshift_mode = 2;
        in_dtype    = 3;
        outp_mode   = 6-log2(o_precision);
end

l0_mode   = 0;
cnt0_value = in_num;
cnt1_value = intval;


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%fid1= fopen('../../assembler/test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
fprintf(fid1,'rst sel=reset,master0,pecore,regtab1,regtab2,regtab3,iowr,router\n');
% src1/scale_a/src2/scale_b/dst/size/(in_dtype,ou_dtype,shift,api_type)
fprintf(fid1,'ldm  r0, {r0-r6}\n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'lsr r7, #8 \n');
fprintf(fid1,'and r7, #0x03 \n');%ou_type
fprintf(fid1,'mov r12, r6 \n');
fprintf(fid1,'lsr r12, #16 \n');
fprintf(fid1,'and r12, #0xF \n');%shift
fprintf(fid1,'mov r13, r6 \n');
fprintf(fid1,'lsr r13, #24 \n');
fprintf(fid1,'and r13, #0x07 \n');%api_type
fprintf(fid1,'and r6, #0x03 \n');%in_type

fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p1\n');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%if(strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_scale'))
%        switch (i_precision)
%        case 8
%                %fprintf(fid1,'setrl r8, #0x%02x%02x   \n',cfg_offset_a,cfg_offset_a);
%                %fprintf(fid1,'setrh r8, #0x%02x%02x   \n',cfg_offset_a,cfg_offset_a);
%        case 16  
%                %fprintf(fid1,'setrl r8, #0x%04x   \n',cfg_offset_a);
%                %fprintf(fid1,'setrh r8, #0x%04x   \n',cfg_offset_a);
%        case 32
%                %fprintf(fid1,'setrl r8, #0x%x   \n',mod(cfg_offset_a,2^16));
%                %fprintf(fid1,'setrh r8, #0x%x   \n',floor(cfg_offset_a/2^16));
%        end
%        fprintf(fid1,'mnts sel=mas0,p0=iord,p1=reg\n');
%else
%        fprintf(fid1,'mnts sel=mas0,p0=iord,p1=iord\n');
%end

fprintf(fid1,'cmp r13, #0x04 \n');%cfg_check_type=="vector_offset"
fprintf(fid1,'beq #5 \n');
fprintf(fid1,'cmp r13, #0x01 \n');%cfg_check_type=="vector_scale"
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'mnts sel=mas0,p0=iord,p1=iord\n');
fprintf(fid1,'b #19 \n');
fprintf(fid1,'cmp r6, #0x02 \n');%i_precision==16
fprintf(fid1,'beq #11 \n');
fprintf(fid1,'cmp r6, #0x03 \n');%i_precision==32
fprintf(fid1,'beq #13 \n');
fprintf(fid1,'mov r8, r1 \n');%i_precision==8
fprintf(fid1,'lsl r1, #8 \n');
fprintf(fid1,'orr r8, r1 \n');
fprintf(fid1,'lsl r1, #8 \n');
fprintf(fid1,'orr r8, r1 \n');
fprintf(fid1,'lsl r1, #8 \n');
fprintf(fid1,'orr r8, r1 \n');
fprintf(fid1,'b #6 \n');
fprintf(fid1,'mov r8, r1 \n');
fprintf(fid1,'lsl r1, #16 \n');
fprintf(fid1,'orr r8, r1 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'mov r8, r1 \n');
fprintf(fid1,'mnts sel=mas0,p0=iord,p1=reg\n');

fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');

fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
%fprintf(fid1,'setrh r8, #%d   //S\n',cnt1_value);
fprintf(fid1,'mov r8, r5   //S\n');
fprintf(fid1,'cmp r6, #0x02 \n'); %0x01:8bit, 0x02:16bit, 0x03:32bit
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'cmp r6, #0x03 \n');
fprintf(fid1,'beq #7 \n')
fprintf(fid1,'lsr r8, #4 \n');
fprintf(fid1,'setrh r8, #1 \n');
fprintf(fid1,'b #6 \n');
fprintf(fid1,'lsr r8, #3 \n');
fprintf(fid1,'setrh r8, #0 \n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'lsr r8, #2 \n');
fprintf(fid1,'setrh r8, #0 \n');

fprintf(fid1,'setrl r10,#16    //SADDR\n');
%fprintf(fid1,'setrl r20,#%d   //P0-BASEADDR\n',mod(i_addr_p0,2^16));
%fprintf(fid1,'setrh r20,#%d                \n',floor(i_addr_p0/2^16));
fprintf(fid1,'mov r20, r0 \n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%if(strcmp(cfg_check_type,'vector_scale'))
%        fprintf(fid1,'setrh r17,#%d                \n',1*2^13);
%        fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%        fprintf(fid1,'setrl r15,#%d                \n',(0+in_mask*2^4)*2^8);
%        fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour7\n');
%else
%        fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%        fprintf(fid1,'setrl r10,#16   //SADDR\n');
%        fprintf(fid1,'setrl r22,#%d   //P0-BASEADDR\n',mod(i_addr_p1,2^16));
%        fprintf(fid1,'setrh r22,#%d                \n',floor(i_addr_p1/2^16));
%        fprintf(fid1,'setrh r17,#%d                \n',1*2^13);
%        fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%        fprintf(fid1,'setrl r15,#%d                \n',(0+in_mask*2^4)*2^8);
%        fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour7\n');
%end


fprintf(fid1,'cmp r13, #1 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r10,#16   //SADDR\n');
fprintf(fid1,'mov r22,r2                \n');
fprintf(fid1,'setrh r17,#%d                \n',1*2^13);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrh r17,#%d                \n',1*2^13);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');

fprintf(fid1,'mov r15, r5   //S\n');
fprintf(fid1,'cmp r6, #0x02 \n'); %0x01:8bit, 0x02:16bit, 0x03:32bit
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'cmp r6, #0x03 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'lsl r15, #12 \n');
fprintf(fid1,'and r15, #0xFFFF \n');%4+3+9
fprintf(fid1,'b #6 \n');
fprintf(fid1,'lsl r15, #13 \n');%3+4+9
fprintf(fid1,'and r15, #0xFFFF \n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'lsl r15, #14 \n');%2+5+9
fprintf(fid1,'and r15, #0xFFFF \n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour7\n');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf(fid1,'//-------------- pe config ---------------\n');
%if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_sub') || strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_mul_add'))
%    fprintf(fid1,'setrl r8,   #0x%x  \n',mod(alpha,2^16)  );
%    fprintf(fid1,'setrh r8,   #0x%x  \n',floor(alpha/2^16));
%    fprintf(fid1,'setrl r10,  #0x%x  \n',mod(belta,2^16)  );
%    fprintf(fid1,'setrh r10,  #0x%x  \n',floor(belta/2^16));
%    fprintf(fid1,'mov r9, r8         \n');
%    fprintf(fid1,'mov r11,r10        \n');
%end

fprintf(fid1,'cmp r6, #0x02 \n'); %0x01:8bit, 0x02:16bit, 0x03:32bit
fprintf(fid1,'beq __vector_16bit_branch \n');
fprintf(fid1,'cmp r6, #0x03 \n');
fprintf(fid1,'beq __vector_32bit_branch \n');
fprintf(fid1,'cmp r13, #2 \n');%vector_add
fprintf(fid1,'beq #19 \n');%
fprintf(fid1,'cmp r13, #4 \n');%vector_offset
fprintf(fid1,'beq #17 \n');
fprintf(fid1,'cmp r13, #3 \n');%vector_sub
fprintf(fid1,'beq #20 \n');
fprintf(fid1,'cmp r13, #5 \n');%vector_mul_add,alpha
fprintf(fid1,'beq #2 \n');
fprintf(fid1,'b __vector_all_end \n');
fprintf(fid1,'mov r8, r3 \n');
fprintf(fid1,'mul r8, #0x101 \n');
fprintf(fid1,'mov r9, r8 \n');
fprintf(fid1,'lsl r8, #16 \n');
fprintf(fid1,'add r8, r9 \n');
fprintf(fid1,'mov r10, r1 \n');
fprintf(fid1,'mul r10, #0x101 \n');
fprintf(fid1,'mov r9, r10 \n');
fprintf(fid1,'lsl r10, #16 \n');
fprintf(fid1,'add r10, r9 \n');
fprintf(fid1,'b __vector_branch_end \n');
fprintf(fid1,'setrl r8, #0x101 \n');%vector_add/offset,alpha
fprintf(fid1,'setrh r8, #0x101 \n');
fprintf(fid1,'setrl r10, #0x101 \n');
fprintf(fid1,'setrh r10, #0x101 \n');
fprintf(fid1,'b __vector_branch_end \n');
fprintf(fid1,'setrl r8, #0xFFFF \n');%vector_sub,alpha
fprintf(fid1,'setrh r8, #0xFFFF \n');
fprintf(fid1,'setrl r10, #0x101 \n');
fprintf(fid1,'setrh r10, #0x101 \n');
fprintf(fid1,'b __vector_branch_end \n');

fprintf(fid1,'__vector_16bit_branch: \n')
fprintf(fid1,'cmp r13, #2 \n');%vector_add
fprintf(fid1,'beq #15 \n');
fprintf(fid1,'cmp r13, #4 \n');%vector_offset
fprintf(fid1,'beq #13 \n');
fprintf(fid1,'cmp r13, #3 \n');%vector_sub
fprintf(fid1,'beq #15 \n');
fprintf(fid1,'cmp r13, #5 \n');
fprintf(fid1,'beq #2 \n');
fprintf(fid1,'b __vector_branch_end \n');
fprintf(fid1,'mov r8, r3 \n');%vector_mul_add,alpha
fprintf(fid1,'lsl r8, #16 \n');
fprintf(fid1,'add r8, r3 \n');
fprintf(fid1,'mov r10, r1 \n');%vector_mul_add,belta
fprintf(fid1,'lsl r10, #16 \n');
fprintf(fid1,'add r10, r1 \n');
fprintf(fid1,'b __vector_branch_end \n');
fprintf(fid1,'setrl r8, #0x1 \n');%vector_add,alpha
fprintf(fid1,'setrh r8, #0x1 \n');%vector_add,alpha
fprintf(fid1,'setrl r10, #0x1 \n');
fprintf(fid1,'setrh r10, #0x1 \n');
fprintf(fid1,'b __vector_branch_end \n');
fprintf(fid1,'setrl r8, #0xFFFF \n');%vector_sub
fprintf(fid1,'setrh r8, #0xFFFF \n');%vector_sub
fprintf(fid1,'setrl r10, #0x1 \n');
fprintf(fid1,'setrh r10, #0x1 \n');
fprintf(fid1,'b __vector_branch_end \n');

fprintf(fid1,'__vector_32bit_branch: \n')
fprintf(fid1,'cmp r13, #2 \n');%vector_add
fprintf(fid1,'beq #11 \n');%
fprintf(fid1,'cmp r13, #4 \n');%vector_offset
fprintf(fid1,'beq #9 \n');
fprintf(fid1,'cmp r13, #3 \n');%vector_sub
fprintf(fid1,'beq #10 \n');
fprintf(fid1,'cmp r13, #5 \n');%vector_mul_add
fprintf(fid1,'beq #2 \n');
fprintf(fid1,'b __vector_branch_end \n');
fprintf(fid1,'mov r8, r3 \n');%vector_mul_add,alpha
fprintf(fid1,'mov r10, r1 \n');%vector_mul_add,belta
fprintf(fid1,'b __vector_branch_end \n');
fprintf(fid1,'mov r8, #0x1 \n');%vector_add,alpha
fprintf(fid1,'mov r10, #0x1 \n');
fprintf(fid1,'b __vector_branch_end \n');
fprintf(fid1,'setrl r8, #0xFFFF \n');%vector_sub,alpha
fprintf(fid1,'setrh r8, #0xFFFF \n');%vector_sub,alpha
fprintf(fid1,'mov r10, #0x1 \n');
fprintf(fid1,'__vector_branch_end: \n');
fprintf(fid1,'mov r9, r8 \n');
fprintf(fid1,'mov r11,r10 \n');

fprintf(fid1,'__vector_all_end: \n');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%fprintf(fid1,'setrl r22, #0x%x       // SIGN_SELC \n',sign_selc);
%fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
%fprintf(fid1,'setrl r23, #0x00%x0    // SHIFT_MODE \n',rshift_mode);
%fprintf(fid1,'setrh r23, #0x%x       // SHIFT_VALUE\n',com_shift);
%fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
%fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
%fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
%fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
%fprintf(fid1,'setrl r26, #0x%x%x%x%x // SIGN_DET\n',bs_r*4+bs_l,aux_mode*4+l0_mode,inband_w*4+phase_mode,sign_mode);    
%fprintf(fid1,'setrh r26, #0x0%x%x%x             \n',cnt_t,log2(o_precision)-3,in_dtype);
%fprintf(fid1,'setrl r27, #0x%x       // INTEGR LENGTH\n',integr_len);
%fprintf(fid1,'dprc  intgnet=%d,comshift=0,outlayer=1,intgnet-mode=%d,outlayer-mode=%d\n',intg_net,intg_mode,outp_mode);

fprintf(fid1,'movh r23, r12 \n');%set com_shift
fprintf(fid1,'setrl r22, #0x00 \n');
fprintf(fid1,'cmp r6, #0x02 \n'); %0x01:8bit, 0x02:16bit, 0x03:32bit
fprintf(fid1,'beq #21 \n');
fprintf(fid1,'cmp r6, #0x03 \n');
fprintf(fid1,'beq #37 \n');
fprintf(fid1,'setrh r22, #0x2222 \n');
fprintf(fid1,'setrl r23, #0x0000 \n');
fprintf(fid1,'setrl r24, #0x5442 \n');
fprintf(fid1,'setrh r24, #0x5442 \n');
fprintf(fid1,'setrl r25, #0x5442 \n');
fprintf(fid1,'setrh r25, #0x5442 \n');
fprintf(fid1,'setrl r26, #0x5000 \n');% 1*4+1,0*4+0,0*4+0,0
fprintf(fid1,'cmp r7, #0x02 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'cmp r7, #0x03 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'setrh r26, #0x0001 \n');% 0,0,1
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=4,outlayer-mode=1 \n');
fprintf(fid1,'b __pe_config_end \n');
fprintf(fid1,'setrh r26, #0x0011 \n');% 0,1,1
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=4,outlayer-mode=0 \n');
fprintf(fid1,'b __pe_config_end \n');
fprintf(fid1,'setrh r26, #0x0021 \n');% 0,2,1
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=4,outlayer-mode=0 \n');
fprintf(fid1,'b __pe_config_end \n');

fprintf(fid1,'setrh r22, #0x6262 \n');
fprintf(fid1,'setrl r23, #0x0001 \n');
fprintf(fid1,'setrl r24, #0x5542 \n');
fprintf(fid1,'setrh r24, #0x29C3 \n');
fprintf(fid1,'setrl r25, #0x5542 \n');
fprintf(fid1,'setrh r25, #0x29C3 \n');
fprintf(fid1,'setrl r26, #0x5011 \n');% 1*4+1,0*4+0,0*4+1,1
fprintf(fid1,'cmp r7, #0x02 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'cmp r7, #0x03 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'setrh r26, #0x0102 \n'); 1,0,2
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=3,outlayer-mode=2 \n');
fprintf(fid1,'b __pe_config_end \n');
fprintf(fid1,'setrh r26, #0x0112 \n'); 1,1,2
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=3,outlayer-mode=1 \n');
fprintf(fid1,'b __pe_config_end \n');
fprintf(fid1,'setrh r26, #0x0122 \n'); 1,2,2
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=3,outlayer-mode=0 \n');
fprintf(fid1,'b __pe_config_end \n');

fprintf(fid1,'setrh r22, #0x4343 \n');
fprintf(fid1,'setrl r23, #0x0002 \n');
fprintf(fid1,'setrl r24, #0x557E \n');
fprintf(fid1,'setrh r24, #0x29FF \n');
fprintf(fid1,'setrl r25, #0x557E \n');
fprintf(fid1,'setrh r25, #0x29FF \n');
fprintf(fid1,'setrl r26, #0x5012 \n');% 1*4+1,0*4+0,0*4+1,2
fprintf(fid1,'cmp r7, #0x02 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'cmp r7, #0x03 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'setrh r26, #0x0103 \n');%1,0,3
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=3 \n');
fprintf(fid1,'b __pe_config_end \n');
fprintf(fid1,'setrh r26, #0x0113 \n');%1,1,3
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=2 \n');
fprintf(fid1,'b __pe_config_end \n');
fprintf(fid1,'setrh r26, #0x0123 \n');%1,2,3
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1 \n');
fprintf(fid1,'__pe_config_end: \n');
fprintf(fid1,'cmp r13, #0 \n');%set integr_len
fprintf(fid1,'beq #5 \n');
fprintf(fid1,'cmp r13, #1 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrl r27, #1 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrl r27, #0 \n');
fprintf(fid1,'setrh r27, #0 \n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf(fid1,'//-------------- iowr config -----------------\n');
    fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
    %fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
    %fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));
    fprintf(fid1,'mov r20,r4 \n');
    %fprintf(fid1,'setrl r18,#%d   //channel length low  16bit\n',mod(ou_num,2^16));
    %fprintf(fid1,'setrh r18,#%d   //channel length high 16bit\n',floor(ou_num/2^16));
    fprintf(fid1,'mov r18, r5 \n');
    fprintf(fid1,'cmp r7, #0x02 \n'); %0x01:8bit, 0x02:16bit, 0x03:32bit
    fprintf(fid1,'beq #4 \n');
    fprintf(fid1,'cmp r7, #0x03 \n');
    fprintf(fid1,'beq #4 \n');
    fprintf(fid1,'b #4 \n');
    fprintf(fid1,'lsl r18, #1 \n');
    fprintf(fid1,'b #2 \n');
    fprintf(fid1,'lsl r18, #2 \n');
    fprintf(fid1,'setrl r19,#1    //channel number\n');
    fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
    fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
    %fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
    fprintf(fid1,'cmp r6, r7 \n');
    fprintf(fid1,'beq #23 \n');%i_precision==o_precision
    fprintf(fid1,'cmp r6, #0x01 \n');
    fprintf(fid1,'beq #9 \n');%i_precision==Int8
    fprintf(fid1,'cmp r6, #0x02 \n');
    fprintf(fid1,'beq #13 \n');%i_precision==Int16
    fprintf(fid1,'cmp r7, #0x01 \n');
    fprintf(fid1,'beq #3 \n');%i_precision==Int32,o_precision==Int8
    fprintf(fid1,'iowr bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1 \n');
    fprintf(fid1,'b #16 \n');
    fprintf(fid1,'iowr bw=32bit,ch3=0,ch2=0,ch1=0,ch0=1 \n')
    fprintf(fid1,'b #14 \n');
    fprintf(fid1,'cmp r7, #0x02 \n');
    fprintf(fid1,'beq #3 \n');%i_precision==Int8,o_precision==Int16
    fprintf(fid1,'iowr bw=512bit,ch3=0,ch2=0,ch1=0,ch0=1 \n');
    fprintf(fid1,'b #10 \n');
    fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1 \n');
    fprintf(fid1,'b #8 \n');
    fprintf(fid1,'cmp r7, #0x03 \n');
    fprintf(fid1,'beq #3 \n');
    fprintf(fid1,'iowr bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1 \n');
    fprintf(fid1,'b #4 \n');
    fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1 \n');
    fprintf(fid1,'b #2 \n');
    fprintf(fid1,'iowr bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1 \n');

    fprintf(fid1,'init start-master0,start-pe,start-iowr \n');
    fprintf(fid1,'wait iowr\n');
    %fprintf(fid1,'wait interrupt\n');
    fprintf(fid1,'mov r0, #0\n');
    fprintf(fid1,'bl lr\n');
fclose(fid1);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

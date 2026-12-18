function vector_cmp_v5(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_precision    = 8;
o_precision    = 8;

i_addr_p0      = 0x30000000;
i_addr_p1      = 0;

o_addr         = 0;
cfg_size       = 18688;


cfg_check_type ={'vv','vs'};
id             = 1;

scalar     = -1;

%0: v0 >  v1
%1: v0 >= v1
%2: v0 <  v1
%3: v0 <= v1
%4: v0 == v1
mode           = 1;

 %%if(strcmp(cfg_check_type,'vv'))
 %% switch mode
 %%   case 0
 %%     ou_data_shift = in_data_p0> in_data_p1;
 %%   case 1
 %%     ou_data_shift = in_data_p0>=in_data_p1;
 %%   case 2
 %%     ou_data_shift = in_data_p0< in_data_p1;
 %%   case 3
 %%     ou_data_shift = in_data_p0<=in_data_p1;
 %%   case 4
 %%     ou_data_shift = in_data_p0==in_data_p1;
 %% end
 %%else 
 %% switch mode
 %%   case 0
 %%    ou_data_shift = in_data_p0> scalar;
 %%  case 1
 %%    ou_data_shift = in_data_p0>=scalar;
 %%  case 2
 %%    ou_data_shift = in_data_p0< scalar;
 %%  case 3
 %%   ou_data_shift = in_data_p0<=scalar;
 %% case 4
 %%   ou_data_shift = in_data_p0==scalar;
 %%end
%%end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
switch (mode)
	case {1,3}
		cmp_flg=1;
	case {0,2}
		cmp_flg=2;
	case {4}
		cmp_flg=3;
end


in_num = ceil(cfg_size * i_precision /128);    %modify 64 bandwidth to 256
in_mask= mod (cfg_size * i_precision, 128)/8;
ou_num = cfg_size * o_precision/8;
 
iow_bw=128*o_precision/i_precision;


%com_shift = cfg_shift+64*cfg_shift_type;

switch(i_precision)
    case  8
        dp_c        = 0;
        dp_h        = 0;
        dp_w        = 0;
        sign_mode   = 0;
        %phase_mode  = 0;
        inband_w    = 0;
        %aux_mode    = 0;
        bs_l        = 1;
        bs_r        = 1;
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('4444');
        mmac0       = hex2dec('5442');
        mmac1       = hex2dec('5442');
        mmac2       = hex2dec('5442');
        mmac3       = hex2dec('5442');
        %integr_len  = 0;
        %if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_sub'))
            phase_mode  = 1;
            aux_mode    = 1;
            integr_len  = 1;
            %if(strcmp(cfg_check_type,'vector_add'))
            %    offset_a = 1+2^8+2^16+2^24; 
            %    offset_b = 1+2^8+2^16+2^24; 
            %else
            if(mode==1||mode==2) 
                offset_a = (2^8-1)*(1+2^8+2^16+2^24); 
                offset_b = 1+2^8+2^16+2^24; 
            else
                offset_a = 1+2^8+2^16+2^24; 
                offset_b = (2^8-1)*(1+2^8+2^16+2^24); 
            end
            %end
        %end
        scalar_hex  = (scalar<0)*2^8+scalar;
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
        %phase_mode  = 1;
        inband_w    = 0;
        %aux_mode    = 0;
        bs_l        = 1;
        bs_r        = 1;
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('2424');
        mmac0       = hex2dec('5542');
        mmac1       = hex2dec('29C3');
        mmac2       = hex2dec('5542');
        mmac3       = hex2dec('29C3');
        %integr_len  = 0;
        %if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_sub'))
            phase_mode  = 2;
            aux_mode    = 1;
            integr_len  = 1;
            %if(strcmp(cfg_check_type,'vector_add'))
            %    offset_a = 1+2^16; 
            %    offset_b = 1+2^16; 
            %else
            if(mode==1||mode==2) 
                offset_a = (2^16-1)*(1+2^16); 
                offset_b = 1+2^16; 
            else
                offset_a = 1+2^16; 
                offset_b = (2^16-1)*(1+2^16); 
            end

            %end
        %end
        scalar_hex  = (scalar<0)*2^16+scalar;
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
        %phase_mode  = 1;
        inband_w    = 0;
        %aux_mode    = 0;
        bs_l        = 1;
        bs_r        = 1;
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('2525');
        mmac0       = hex2dec('557E');
        mmac1       = hex2dec('29FF');
        mmac2       = hex2dec('557E');
        mmac3       = hex2dec('29FF');
        %integr_len  = 0;
        %if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_sub'))
            phase_mode  = 2;
            aux_mode    = 1;
            integr_len  = 1;
            if(mode==1||mode==2) 
                offset_a = 2^32-1; 
                offset_b = 1; 
            else
                offset_a = 1; 
                offset_b = 2^32-1; 
            end
        %end
        scalar_hex  = (scalar<0)*2^32+scalar;
        intg_net    = 2;
        intg_mode   = 2;
        cnt_t       = 1; 
        rshift_mode = 2;
        in_dtype    = 3;
        outp_mode   = 6-log2(o_precision);
end

l0_mode   = 0;

cnt0_value = in_num;

%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%
%fid1= fopen('../../assembler/test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3,hub,pecore\n');
% src1/scale_a/src2/scale_b/dst/size/(in_dtype,ou_dtype,shift,api_type)
fprintf(fid1,'ldm  r0, {r0-r6}\n');

fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p1\n');
%if(strcmp(cfg_check_type,'vs'))
%        switch (i_precision)
%        case 8
%                fprintf(fid1,'setrl r8, #0x%02x%02x   \n',scalar_hex,scalar_hex);
%                fprintf(fid1,'setrh r8, #0x%02x%02x   \n',scalar_hex,scalar_hex);
%       case 16  
%                fprintf(fid1,'setrl r8, #0x%04x   \n',scalar_hex);
%                fprintf(fid1,'setrh r8, #0x%04x   \n',scalar_hex);
%        case 32
%                fprintf(fid1,'setrl r8, #0x%x   \n',mod(scalar_hex,2^16));
%                fprintf(fid1,'setrh r8, #0x%x   \n',floor(scalar_hex/2^16));
%        end
%        fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=reg\n');
%else
%        fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=iord1\n');
%end

fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFFFF \n');
fprintf(fid1,'cmp r7, #0x101 \n');
fprintf(fid1,'beq __connect_branch_8bit \n');
fprintf(fid1,'cmp r7, #0x102 \n');
fprintf(fid1,'beq __connect_branch_16bit \n');
fprintf(fid1,'cmp r7, #0x103 \n');
fprintf(fid1,'beq __connect_branch_32bit \n');
fprintf(fid1,'b __connect_branch_other \n');

fprintf(fid1,'__connect_branch_8bit: \n');
fprintf(fid1,'mov r7, r1 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'orr r8, r7 \n');
fprintf(fid1,'lsl r7, #8 \n');
fprintf(fid1,'orr r8, r7 \n');
fprintf(fid1,'movl r7,r8 \n');
fprintf(fid1,'movh r8,r7 \n');
fprintf(fid1,'b __connect_branch1_end \n');

fprintf(fid1,'__connect_branch_16bit: \n');
fprintf(fid1,'movl r8, r1 \n');
fprintf(fid1,'movh r8, r1 \n');
fprintf(fid1,'b __connect_branch1_end \n');

fprintf(fid1,'__connect_branch_32bit: \n');
fprintf(fid1,'mov r8, r1 \n');
fprintf(fid1,'b __connect_branch1_end \n');

fprintf(fid1,'__connect_branch1_end: \n');
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=reg\n');
fprintf(fid1,'b __connnect_config_end \n');

fprintf(fid1,'__connect_branch_other: \n');
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=iord1\n');
fprintf(fid1,'b __connnect_config_end \n');

fprintf(fid1,'__connnect_config_end: \n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%fprintf(fid1,'//-------------- master config -----------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
%fprintf(fid1,'setrl r10,#16    //SADDR\n');
%fprintf(fid1,'setr  r20,#%d   //P0-BASEADDR\n',i_addr_p0);
%fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
%fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
%if(strcmp(cfg_check_type,'vector_scale'))
%        fprintf(fid1,'setrh r17,#%d                \n',1*2^13);
%        fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%        fprintf(fid1,'setrl r15,#%d                \n',mod(in_mask*2^12,2^16));
%        fprintf(fid1,'setrh r15,#%d                \n',floor(in_mask*2^12/2^16));
%        fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour1\n');
%else
%        fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%        fprintf(fid1,'setrl r10,#16   //SADDR\n');
%       fprintf(fid1,'setr  r20,#%d                \n',i_addr_p1);
%       fprintf(fid1,'setrh r17,#%d                \n',1*2^13);
%        fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%        fprintf(fid1,'setrl r15,#%d                \n',(0+in_mask*2^4)*2^8);
%        fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
%end

fprintf(fid1,'//-------------- master config -----------\n');
fprintf(fid1, 'mov r7, r6 \n');
fprintf(fid1, 'and r7, #0xFF \n');
fprintf(fid1, 'cmp r7, #0x1 \n');
fprintf(fid1, 'beq #9 \n');
fprintf(fid1, 'cmp r7, #0x02 \n');
fprintf(fid1, 'beq #13 \n');
fprintf(fid1, 'mov r7, r5 \n');
fprintf(fid1, 'andl r7, #0xFF00 \n');
fprintf(fid1, 'add r7, #0x3FF \n');
fprintf(fid1, 'lsr r7, #10 \n');
fprintf(fid1, 'movl r8, r7 \n');
fprintf(fid1, 'b #12 \n');
fprintf(fid1, 'mov r7, r5 \n');
fprintf(fid1, 'andl r7, #0xFF00 \n');
fprintf(fid1, 'add r7, #0xFFF \n');
fprintf(fid1, 'lsr r7, #12 \n');
fprintf(fid1, 'movl r8, r7 \n');
fprintf(fid1, 'b #6 \n');
fprintf(fid1, 'mov r7, r5 \n');
fprintf(fid1, 'andl r7, #0xFF00 \n');
fprintf(fid1, 'add r7, #0x7FF \n')
fprintf(fid1, 'lsr r7, #11 \n');
fprintf(fid1, 'movl r8, r7 \n');
fprintf(fid1,'setrl r10,#16    //SADDR\n');
fprintf(fid1,'mov r20, r0 \n');
fprintf(fid1,'andm r20, #0x7fff \n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r10, #16   //SADDR\n');
fprintf(fid1,'mov r20,r2 \n');
fprintf(fid1,'setrh r17,#0x2000 \n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0x2 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'cmp r7, #0x3 \n');
fprintf(fid1,'beq #9 \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0xF00 \n');
fprintf(fid1,'lsl r7, #4 \n');%4+3,3+9-8
fprintf(fid1,'b #8 \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0x700 \n');
fprintf(fid1,'lsl r7, #5 \n');%3+4,4+9-8
fprintf(fid1,'b #4 \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0x300 \n');
fprintf(fid1,'lsl r7, #6 \n');%2+5,5+9-8
fprintf(fid1,'movl r15, r7 \n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setr r8,   #0x%x  \n',offset_a  );
%fprintf(fid1,'setr r10,  #0x%x  \n',offset_b  );
%fprintf(fid1,'mov r9, r8         \n');
%fprintf(fid1,'mov r11,r10        \n');
%fprintf(fid1,'setrl r22, #0x%x       // SIGN_SELC \n',sign_selc);
%fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
%fprintf(fid1,'setrh r23, #0x00%x%x   // SHIFT_MODE \n',rshift_mode,cmp_flg*4);
%fprintf(fid1,'setrl r23, #0x0000     // SHIFT_VALUE\n');
%fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
%fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
%fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
%fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
%fprintf(fid1,'setrl r26, #0x%x%x%x%x // SIGN_DET\n',bs_r*4+bs_l,aux_mode*4+l0_mode,inband_w*4+phase_mode,sign_mode);    
%fprintf(fid1,'setrh r26, #0x0%x%x%x             \n',cnt_t,log2(o_precision)-3,in_dtype);
%fprintf(fid1,'setrl r27, #0x%x       // INTEGR LENGTH\n',integr_len);
%fprintf(fid1,'setrh r27, #0          // INTEGR LENGTH\n');
%fprintf(fid1,'dprc  intgnet=%d,comshift=0,outlayer=1,intgnet-mode=%d,outlayer-mode=%d\n',intg_net,intg_mode,outp_mode);

fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0x01 \n');
fprintf(fid1,'beq __pe_config_branch_8bit \n')
fprintf(fid1,'cmp r7, #0x02 \n');
fprintf(fid1,'beq __pe_config_branch_16bit \n')
fprintf(fid1,'cmp r7, #0x03 \n');
fprintf(fid1,'beq __pe_config_branch_32bit \n')

fprintf(fid1,'__pe_config_branch_8bit: \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #1 \n');
fprintf(fid1,'beq #8 \n');
fprintf(fid1,'cmp r7, #2 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'setrl r8, #0x101 \n');
fprintf(fid1,'setrh r8, #0x101 \n');
fprintf(fid1,'setrl r10, #0xFFFF \n');
fprintf(fid1,'setrh r10, #0xFFFF \n');
fprintf(fid1,'b #5 \n');
fprintf(fid1,'setrl r8, #0xFFFF \n');
fprintf(fid1,'setrh r8, #0xFFFF \n');
fprintf(fid1,'setrl r10, #0x101 \n');
fprintf(fid1,'setrh r10, #0x101 \n');
fprintf(fid1,'mov r9, r8         \n');
fprintf(fid1,'mov r11,r10        \n');
fprintf(fid1,'setrl r22, #0x0000 \n');
fprintf(fid1,'setrh r22, #0x4444 \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0 \n');
fprintf(fid1,'beq #11 \n');
fprintf(fid1,'cmp r7, #1 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'cmp r7, #2 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'cmp r7, #3 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'cmp r7, #4 \n');
fprintf(fid1,'beq #5 \n');
fprintf(fid1,'setrh r23, #0x0004 \n')
fprintf(fid1,'b #5 \n');
fprintf(fid1,'setrh r23, #0x0008 \n')
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrh r23, #0x000C \n')
fprintf(fid1,'b #1 \n');
fprintf(fid1,'setrl r23, #0x0000 \n');
fprintf(fid1,'setrl r24, #0x5442 \n');
fprintf(fid1,'setrh r24, #0x5442 \n');
fprintf(fid1,'setrl r25, #0x5442 \n');
fprintf(fid1,'setrh r25, #0x5442 \n');
fprintf(fid1,'setrl r26, #0x5410 \n')%bs_r*4+bs_l,aux_mode*4+l0_mode,inband_w*4+phase_mode,sign_mode  1*4+1,1*4+0,0*4+1,0
fprintf(fid1,'setrh r26, #0x0001 \n');%cnt_t,log2(o_precision)-3,in_dtype
fprintf(fid1,'setrl r27, #0x1 \n');%integr_len
fprintf(fid1,'setrh r27, #0 // INTEGR LENGTH\n');
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=4,outlayer-mode=1 \n');%intg_net,intg_mode,outp_mode
fprintf(fid1,'b __pe_config_branch_end \n');

fprintf(fid1,'__pe_config_branch_16bit: \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #1 \n');
fprintf(fid1,'beq #8 \n');
fprintf(fid1,'cmp r7, #2 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'setrl r8, #0x1 \n');
fprintf(fid1,'setrh r8, #0x1 \n');
fprintf(fid1,'setrl r10, #0xFFFF \n');
fprintf(fid1,'setrh r10, #0xFFFF \n');
fprintf(fid1,'b #5 \n');
fprintf(fid1,'setrl r8, #0xFFFF \n');
fprintf(fid1,'setrh r8, #0xFFFF \n');
fprintf(fid1,'setrl r10, #0x1 \n');
fprintf(fid1,'setrh r10, #0x1 \n');
fprintf(fid1,'mov r9, r8         \n');
fprintf(fid1,'mov r11,r10        \n');
fprintf(fid1,'setrl r22, #0x0000 \n');
fprintf(fid1,'setrh r22, #0x2424 \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0 \n');
fprintf(fid1,'beq #11 \n');
fprintf(fid1,'cmp r7, #1 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'cmp r7, #2 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'cmp r7, #3 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'cmp r7, #4 \n');
fprintf(fid1,'beq #5 \n');
fprintf(fid1,'setrh r23, #0x0014 \n')
fprintf(fid1,'b #5 \n');
fprintf(fid1,'setrh r23, #0x0018 \n')
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrh r23, #0x001C \n')
fprintf(fid1,'b #1 \n');
fprintf(fid1,'setrl r23, #0x0000 \n');
fprintf(fid1,'setrl r24, #0x5542 \n');
fprintf(fid1,'setrh r24, #0x29C3 \n');
fprintf(fid1,'setrl r25, #0x5542 \n');
fprintf(fid1,'setrh r25, #0x29C3 \n');
fprintf(fid1,'setrl r26, #0x5421 \n')%bs_r*4+bs_l,aux_mode*4+l0_mode,inband_w*4+phase_mode,sign_mode  1*4+1,1*4+0,0*4+2,1
fprintf(fid1,'setrh r26, #0x0112 \n');%cnt_t,log2(o_precision)-3,in_dtype
fprintf(fid1,'setrl r27, #0x1 \n');%integr_len
fprintf(fid1,'setrh r27, #0 // INTEGR LENGTH\n');
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=3,outlayer-mode=1 \n');%intg_net,intg_mode,outp_mode
fprintf(fid1,'b __pe_config_branch_end \n');

fprintf(fid1,'__pe_config_branch_32bit: \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #1 \n');
fprintf(fid1,'beq #8 \n');
fprintf(fid1,'cmp r7, #2 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'setrl r8, #0x1 \n');
fprintf(fid1,'setrh r8, #0x0 \n');
fprintf(fid1,'setrl r10, #0xFFFF \n');
fprintf(fid1,'setrh r10, #0xFFFF \n');
fprintf(fid1,'b #5 \n');
fprintf(fid1,'setrl r8, #0xFFFF \n');
fprintf(fid1,'setrh r8, #0xFFFF \n');
fprintf(fid1,'setrl r10, #0x1 \n');
fprintf(fid1,'setrh r10, #0x0 \n');
fprintf(fid1,'mov r9, r8 \n');
fprintf(fid1,'mov r11,r10 \n');
fprintf(fid1,'setrl r22, #0x0000 \n');
fprintf(fid1,'setrh r22, #0x2525 \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0 \n');
fprintf(fid1,'beq #11 \n');
fprintf(fid1,'cmp r7, #1 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'cmp r7, #2 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'cmp r7, #3 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'cmp r7, #4 \n');
fprintf(fid1,'beq #5 \n');
fprintf(fid1,'setrh r23, #0x0024 \n')
fprintf(fid1,'b #5 \n');
fprintf(fid1,'setrh r23, #0x0028 \n')
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrh r23, #0x002C \n')
fprintf(fid1,'b #1 \n');
fprintf(fid1,'setrl r23, #0x0000 \n');
fprintf(fid1,'setrl r24, #0x557E \n');
fprintf(fid1,'setrh r24, #0x29FF \n');
fprintf(fid1,'setrl r25, #0x557E \n');
fprintf(fid1,'setrh r25, #0x29FF \n');
fprintf(fid1,'setrl r26, #0x5422 \n')%bs_r*4+bs_l,aux_mode*4+l0_mode,inband_w*4+phase_mode,sign_mode  1*4+1,1*4+0,0*4+2,2
fprintf(fid1,'setrh r26, #0x0123 \n');%cnt_t,log2(o_precision)-3,in_dtype
fprintf(fid1,'setrl r27, #0x1 \n');%integr_len
fprintf(fid1,'setrh r27, #0 // INTEGR LENGTH\n');
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1 \n');%intg_net,intg_mode,outp_mode
fprintf(fid1,'b __pe_config_branch_end \n');
fprintf(fid1,'__pe_config_branch_end: \n');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setr  r20,#%d   //address \n',o_addr); 
fprintf(fid1,'mov r20,r4 \n');
%fprintf(fid1,'setr  r18,#%d   //channel length low  16bit\n',ou_num);
fprintf(fid1,'mov r7,r6 \n');
fprintf(fid1,'lsr r7,#16 \n');
fprintf(fid1,'and r7,#0xFF \n');
fprintf(fid1,'cmp r7,#0x2 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'cmp r7,#0x3 \n');
fprintf(fid1,'beq #8 \n');
fprintf(fid1,'mov r18,r5 \n');
fprintf(fid1,'lsr r18,#8 \n');
fprintf(fid1,'b #8 \n');
fprintf(fid1,'mov r18,r5 \n');
fprintf(fid1,'lsr r18,#7 \n');
fprintf(fid1,'andl r18,#0xFFFE \n');
fprintf(fid1,'b #4 \n');
fprintf(fid1,'mov r18,r5 \n');
fprintf(fid1,'lsr r18,#6 \n');
fprintf(fid1,'andl r18,#0xFFFC \n');
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setr  r21,#0    //interval \n');
%fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
fprintf(fid1,'iowr bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1 \n');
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





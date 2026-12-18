function vector_operator_v6(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_precision    = 8;
o_precision    = 8;
i_addr_p0      = 0x30000000;
i_addr_p1      = 0;
o_addr         = 0;
cfg_shift_type = 0;
cfg_shift      = 1;
cfg_size       = 18688;

cfg_check_type = {'vector_mul','vector_scale','vector_add','vector_sub','vector_offset','vector_mul_add'};
id=5;
cfg_check_type = 'vector_add'

cfg_offset_a     = -1;%%scale
cfg_offset_b     = 89;%%scale,The two scales do not support being configured with negative maximum values simultaneously.
p0_in_flash      = 1; %% only supprot vector_conj/vector_offset/vector_scale (operation of a single vector)

%case_name      = cfg_check_type{id};

%%switch (cfg_check_type)
%%    case 'vector_mul'
%%        ou_data_shift = floor((in_data_p0.*in_data_p1)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%    case 'vector_scale'
%%        ou_data_shift = floor((in_data_p0.*cfg_offset_a)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%    case 'vector_add'
%%        ou_data_shift = floor((in_data_p0+in_data_p1)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%    case 'vector_sub'
%%        ou_data_shift = floor((in_data_p0-in_data_p1)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%    case 'vector_offset'
%%        ou_data_shift = floor((in_data_p0+cfg_offset_a)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%    case 'vector_mul_add'
%%        ou_data_shift = floor((in_data_p0*cfg_offset_a+in_data_p1*cfg_offset_b)/2^cfg_shift+0.5*(1-cfg_shift_type));
%%end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
in_num = ceil(cfg_size * i_precision /128);    
in_mask= mod (cfg_size * i_precision, 128)/8;
ou_num = cfg_size * o_precision/8;
 
if(i_precision==8)
    iow_bw=128*o_precision/i_precision;
else
    iow_bw=128*o_precision/i_precision;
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
        mlpx_selc   = hex2dec('4444');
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
                alpha = 1+2^8+2^16+2^24; 
                belta = 1+2^8+2^16+2^24; 
            else
                if(strcmp(cfg_check_type,'vector_sub'))
                  alpha = (2^8-1)*(1+2^8+2^16+2^24); 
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

        if(strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_scale'))
          if(cfg_offset_a <0)
            cfg_offset_a = cfg_offset_a+ 2^8;
          else
          end


        else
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
        mlpx_selc   = hex2dec('2424');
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
        if(strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_scale'))
          if(cfg_offset_a <0)
            cfg_offset_a = cfg_offset_a+ 2^16;
          else
          end


        else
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
        mlpx_selc   = hex2dec('2525');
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
        if(strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_scale'))
          if(cfg_offset_a <0)
            cfg_offset_a = cfg_offset_a+ 2^32;
          else
          end



        else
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

%AHB master parameter%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
hprot       = 0*(2^15);%[18:15]
hmasterlock = 0*(2^14);%[14]
huser       = 0*(2^11);%[13:11]
huser_en    = 0*(2^10);%[10]
hburst      = 2*(2^7);%[9:7]  0:signle 1:incr 2:fix4 3:fix8 4:fix16
hburst_len  = 5*(2^0);%[6:0]

ahb_param = hprot + hmasterlock + huser + huser_en + hburst + hburst_len;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%fid1= fopen('../../assembler/test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
fprintf(fid1,'rst sel=reset,master0,pecore,regtab1,regtab2,regtab3,hub\n');
% src1/scale_a/src2/scale_b/dst/size/(in_dtype,ou_dtype,shift,api_type)
fprintf(fid1,'ldm  r0, {r0-r6}\n');

fprintf(fid1,'//-------------- connect -----------------\n');
%if(strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_scale'))
%        switch (i_precision)
%        case 8
%               fprintf(fid1,'setrl r8, #0x%02x%02x   \n',cfg_offset_a,cfg_offset_a);
%                fprintf(fid1,'setrh r8, #0x%02x%02x   \n',cfg_offset_a,cfg_offset_a);
%        case 16  
%               fprintf(fid1,'setrl r8, #0x%04x   \n',cfg_offset_a);
%                fprintf(fid1,'setrh r8, #0x%04x   \n',cfg_offset_a);
%        case 32
%                fprintf(fid1,'setr  r8, #0x%x   \n',cfg_offset_a);
%        end

%        if(p0_in_flash)
%          fprintf(fid1,'mov r9, r8         \n');
%          fprintf(fid1,'mov r10, r8        \n');
%          fprintf(fid1,'mov r11, r8        \n');
%          fprintf(fid1,'mnts sel=pe,row=bs,col=bs\n');
%        else
%          fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p1\n');
%          fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=reg\n');
%          fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
%        end
%else
%        fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p1\n');
%        fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=iord1\n');
%        fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
%end
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFFFF \n');
fprintf(fid1,'cmp r7, #0x401 \n');%cfg_check_type=="vector_offset"
fprintf(fid1,'beq __connect_config_branch1 \n');
fprintf(fid1,'cmp r7, #0x402 \n');%cfg_check_type=="vector_offset"
fprintf(fid1,'beq __connect_config_branch2 \n');
fprintf(fid1,'cmp r7, #0x403 \n');%cfg_check_type=="vector_offset"
fprintf(fid1,'beq __connect_config_branch3 \n');
fprintf(fid1,'cmp r7, #0x101 \n');%cfg_check_type=="vector_scale"
fprintf(fid1,'beq __connect_config_branch1 \n');
fprintf(fid1,'cmp r7, #0x102 \n');%cfg_check_type=="vector_scale"
fprintf(fid1,'beq __connect_config_branch2 \n');
fprintf(fid1,'cmp r7, #0x103 \n');%cfg_check_type=="vector_scale"
fprintf(fid1,'beq __connect_config_branch3 \n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p1\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=iord1\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'b __connect_config_end \n');

fprintf(fid1,'__connect_config_branch1: \n')
fprintf(fid1,'mov r7, r1 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'orr r8, r7 \n');
fprintf(fid1,'lsl r7, #8 \n');
fprintf(fid1,'orr r8, r7 \n');
fprintf(fid1,'movl r7,r8 \n');
fprintf(fid1,'movh r8,r7 \n');
fprintf(fid1,'b __connect_config_branch_end \n');

fprintf(fid1,'__connect_config_branch2: \n')
fprintf(fid1,'movl r8, r1 \n');
fprintf(fid1,'movh r8, r1 \n');
fprintf(fid1,'b __connect_config_branch_end \n');

fprintf(fid1,'__connect_config_branch3: \n')
fprintf(fid1,'mov r8, r1 \n');
fprintf(fid1,'b __connect_config_branch_end \n');

fprintf(fid1,'__connect_config_branch_end: \n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'lsr r7, #24 \n');
fprintf(fid1,'cmp r7, #0 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'mov r9, r8         \n');
fprintf(fid1,'mov r10, r8        \n');
fprintf(fid1,'mov r11, r8        \n');
fprintf(fid1,'mnts sel=pe,row=bs,col=bs\n');
fprintf(fid1,'b __connect_config_end \n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p1\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=reg\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'b __connect_config_end \n');

fprintf(fid1,'__connect_config_end: \n')
fprintf(fid1,'mnts sel=iowr,din=pe\n');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%if(p0_in_flash && (strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_scale')))
%  fprintf(fid1,'//-------------- busrd config -----------------\n');
%  fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%  fprintf(fid1,'setr r8, #%d\n',i_addr_p0);
%  fprintf(fid1,'setr r12, #%d\n',cfg_size*i_precision/8);
%  fprintf(fid1,'setrl r13, #1 \n');
%  fprintf(fid1,'setrh r13, #1 \n');
%  fprintf(fid1,'ares mode=busrd,cfg=1,ahb_param=%d\n',ahb_param);
%  fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=0,reset=0,mode=1,en=1\n');
%else
%  fprintf(fid1,'//-------------- master config -----------\n');
%  fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%  fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
%  fprintf(fid1,'setrl r10,#16    //SADDR\n');
%  fprintf(fid1,'setr  r20,#%d   //P0-BASEADDR\n',i_addr_p0);
%  fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
%  fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
%  if(strcmp(cfg_check_type,'vector_scale'))
%          fprintf(fid1,'setrh r17,#%d                \n',1*2^13);
%         fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%         fprintf(fid1,'setrl r15,#%d                \n',mod(in_mask*2^12,2^16));
%          fprintf(fid1,'setrh r15,#%d                \n',floor(in_mask*2^12/2^16));
%          fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour7\n');
%  else
%          fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%          fprintf(fid1,'setrl r10,#16   //SADDR\n');
%          fprintf(fid1,'setr  r20,#%d                \n',i_addr_p1);
%          fprintf(fid1,'setrh r17,#%d                \n',1*2^13);
%          fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%          fprintf(fid1,'setrl r15,#%d                \n',mod(in_mask*2^12,2^16));
%          fprintf(fid1,'setrh r15,#%d                \n',floor(in_mask*2^12/2^16));
%          fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour7\n');
%  end
%end

fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'lsr r7, #24 \n');
fprintf(fid1,'cmp r7, #0x0 \n');
fprintf(fid1,'beq __master_config_begin \n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x100 \n');
fprintf(fid1,'beq __busrd_config_begin \n');
fprintf(fid1,'cmp r7, #0x400 \n');
fprintf(fid1,'beq __busrd_config_begin \n');
fprintf(fid1,'b __master_config_begin \n');
fprintf(fid1,'__busrd_config_begin: \n');
fprintf(fid1,'//-------------- busrd config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'mov r8, r0 \n');
fprintf(fid1,'andm r8, #0x7fff\n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0x1 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'cmp r7, #0x2 \n');
fprintf(fid1,'beq #8 \n');
fprintf(fid1,'mov r12, r5 \n');
fprintf(fid1,'lsr r12, #8 \n');
fprintf(fid1,'lsl r12, #2 \n');
fprintf(fid1,'b #7 \n');
fprintf(fid1,'mov r12, r5 \n');
fprintf(fid1,'lsr r12, #8 \n');
fprintf(fid1,'b #4 \n');
fprintf(fid1,'mov r12, r5 \n');
fprintf(fid1,'lsr r12, #8 \n');
fprintf(fid1,'lsl r12, #1 \n');
fprintf(fid1,'setrl r13, #1 \n');
fprintf(fid1,'setrh r13, #1 \n');
fprintf(fid1,'ares mode=busrd,cfg=1,ahb_param=%d\n',ahb_param);
fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=0,idle=0,refresh=0,reset=0,mode=1,en=1\n');
fprintf(fid1,'b __pe_config_begin \n');
fprintf(fid1,'__master_config_begin: \n');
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
fprintf(fid1,'andm r20, #0x7fff\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');

fprintf(fid1, 'mov r7, r6 \n');
fprintf(fid1, 'and r7, #0xFF00 \n');
fprintf(fid1, 'cmp r7, #0x100 \n');
fprintf(fid1, 'beq #7 \n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r10, #16   //SADDR\n');
fprintf(fid1,'mov r20,r2 \n');
fprintf(fid1,'setrh r17,#0x2000 \n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrh r17,#0x2000 \n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');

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
fprintf(fid1,'b __pe_config_begin \n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf(fid1,'__pe_config_begin: \n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%if(strcmp(cfg_check_type,'vector_add') || strcmp(cfg_check_type,'vector_sub') || strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_mul_add'))
%    fprintf(fid1,'setr r8,   #0x%x  \n',alpha  );
%    fprintf(fid1,'setr r10,  #0x%x  \n',belta  );
%    fprintf(fid1,'mov r9, r8         \n');
%    fprintf(fid1,'mov r11,r10        \n');
%end

fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x0 \n');
fprintf(fid1,'beq __pe_config_end \n');
fprintf(fid1,'cmp r7, #0x100 \n');
fprintf(fid1,'beq __pe_config_end \n');

fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFFFF \n');
fprintf(fid1,'cmp r7, #0x201 \n'); %0x01:8bit, vector_add
fprintf(fid1,'beq __pe_config_branch1_8bit \n');
fprintf(fid1,'cmp r7, #0x401 \n'); %0x01:8bit, vector_offset
fprintf(fid1,'beq __pe_config_branch1_8bit \n');
fprintf(fid1,'cmp r7, #0x301 \n'); %0x01:8bit, vector_sub
fprintf(fid1,'beq __pe_config_branch2_8bit \n');
fprintf(fid1,'cmp r7, #0x501 \n'); %0x01:8bit, vector_mul_add
fprintf(fid1,'beq __pe_config_branch3_8bit \n');
fprintf(fid1,'cmp r7, #0x202 \n'); %0x02:16bit, vector_add
fprintf(fid1,'beq __pe_config_branch1_16bit \n');
fprintf(fid1,'cmp r7, #0x402 \n'); %0x02:16bit, vector_offset
fprintf(fid1,'beq __pe_config_branch1_16bit \n');
fprintf(fid1,'cmp r7, #0x302 \n'); %0x02:16bit, vector_sub
fprintf(fid1,'beq __pe_config_branch2_16bit \n');
fprintf(fid1,'cmp r7, #0x502 \n'); %0x02:16bit, vector_mul_add
fprintf(fid1,'beq __pe_config_branch3_16bit \n');
fprintf(fid1,'cmp r7, #0x203 \n'); %0x03:32bit, vector_add
fprintf(fid1,'beq __pe_config_branch1_32bit \n');
fprintf(fid1,'cmp r7, #0x403 \n'); %0x03:32bit, vector_offset
fprintf(fid1,'beq __pe_config_branch1_32bit \n');
fprintf(fid1,'cmp r7, #0x303 \n'); %0x03:32bit, vector_sub
fprintf(fid1,'beq __pe_config_branch2_32bit \n');
fprintf(fid1,'cmp r7, #0x503 \n'); %0x03:32bit, vector_mul_add
fprintf(fid1,'beq __pe_config_branch3_32bit \n');

fprintf(fid1,'__pe_config_branch1_8bit: \n');
fprintf(fid1,'setrl r8, #0x101 \n');
fprintf(fid1,'setrh r8, #0x101 \n');
fprintf(fid1,'setrl r10, #0x101 \n');
fprintf(fid1,'setrh r10, #0x101 \n');
fprintf(fid1,'b __pe_config_branch_end \n');

fprintf(fid1,'__pe_config_branch2_8bit: \n');
fprintf(fid1,'setrl r8, #0xFFFF \n');
fprintf(fid1,'setrh r8, #0xFFFF \n');
fprintf(fid1,'setrl r10, #0x101 \n');
fprintf(fid1,'setrh r10, #0x101 \n');
fprintf(fid1,'b __pe_config_branch_end \n');

fprintf(fid1,'__pe_config_branch3_8bit: \n');
fprintf(fid1,'mov r8, #0x101 \n');
fprintf(fid1,'mov r7, r3\n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'mul r8, r7 \n');
fprintf(fid1,'mov r7, r8 \n');
fprintf(fid1,'lsl r8, #16 \n');
fprintf(fid1,'orr r8, r7 \n');
fprintf(fid1,'mov r10, #0x101 \n');
fprintf(fid1,'mov r7, r1 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'mul r10, r7 \n');
fprintf(fid1,'mov r7, r10 \n');
fprintf(fid1,'lsl r10, #16 \n');
fprintf(fid1,'orr r10, r7 \n');
fprintf(fid1,'b __pe_config_branch_end \n');

fprintf(fid1,'__pe_config_branch1_16bit: \n');
fprintf(fid1,'setrl r8, #0x1 \n');
fprintf(fid1,'setrh r8, #0x1 \n');
fprintf(fid1,'setrl r10, #0x1 \n');
fprintf(fid1,'setrh r10, #0x1 \n');
fprintf(fid1,'b __pe_config_branch_end \n');

fprintf(fid1,'__pe_config_branch2_16bit: \n');
fprintf(fid1,'setrl r8, #0xFFFF \n');
fprintf(fid1,'setrh r8, #0xFFFF \n');
fprintf(fid1,'setrl r10, #0x1 \n');
fprintf(fid1,'setrh r10, #0x1 \n');
fprintf(fid1,'b __pe_config_branch_end \n');

fprintf(fid1,'__pe_config_branch3_16bit: \n');
fprintf(fid1,'mov r8, r3 \n');
fprintf(fid1,'lsl r8, #16 \n');
fprintf(fid1,'and r3, #0xFFFF \n');
fprintf(fid1,'add r8, r3 \n');
fprintf(fid1,'mov r10, r1 \n');
fprintf(fid1,'lsl r10, #16 \n');
fprintf(fid1,'and r1, #0xFFFF \n');
fprintf(fid1,'add r10, r1 \n');
fprintf(fid1,'b __pe_config_branch_end \n');

fprintf(fid1,'__pe_config_branch1_32bit: \n');
fprintf(fid1,'mov r8, #0x1 \n');
fprintf(fid1,'mov r10, #0x1 \n');
fprintf(fid1,'b __pe_config_branch_end \n');

fprintf(fid1,'__pe_config_branch2_32bit: \n');
fprintf(fid1,'setrl r8, #0xFFFF \n');
fprintf(fid1,'setrh r8, #0xFFFF \n');
fprintf(fid1,'setrl r10, #0x1 \n');
fprintf(fid1,'setrh r10, #0x0 \n');
fprintf(fid1,'b __pe_config_branch_end \n');

fprintf(fid1,'__pe_config_branch3_32bit: \n');
fprintf(fid1,'mov r8, r3 \n');
fprintf(fid1,'mov r10, r1 \n');
fprintf(fid1,'b __pe_config_branch_end \n');
fprintf(fid1,'__pe_config_branch_end: \n');
fprintf(fid1,'mov r9, r8 \n');
fprintf(fid1,'mov r11,r10 \n');
fprintf(fid1,'b __pe_config_end \n')
fprintf(fid1,'__pe_config_end: \n');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%fprintf(fid1,'setrl r22, #0x%x       // SIGN_SELC \n',sign_selc);
%fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
%fprintf(fid1,'setrh r23, #0x00%x0    // SHIFT_MODE \n',rshift_mode);
%fprintf(fid1,'setrl r23, #0x%x       // SHIFT_VALUE\n',com_shift);
%fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
%fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
%fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
%fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
%fprintf(fid1,'setrl r26, #0x%x%x%x%x // SIGN_DET\n',bs_r*4+bs_l,aux_mode*4+l0_mode,inband_w*4+phase_mode,sign_mode);    
%fprintf(fid1,'setrh r26, #0x0%x%x%x             \n',cnt_t,log2(o_precision)-3,in_dtype);
%fprintf(fid1,'setrl r27, #0x%x       // INTEGR LENGTH\n',integr_len);
%fprintf(fid1,'setrh r27, #0          // INTEGR LENGTH\n');
%fprintf(fid1,'dprc  intgnet=%d,comshift=0,outlayer=1,intgnet-mode=%d,outlayer-mode=%d\n',intg_net,intg_mode,outp_mode);
fprintf(fid1,'setrl r22, #0x00 \n');
fprintf(fid1,'mov r7, r5 \n');%set com_shift
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'movl r23, r7 \n');

fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0x02 \n');
fprintf(fid1,'beq __branch_int16 \n');
fprintf(fid1,'cmp r7, #0x03 \n');
fprintf(fid1,'beq __branch_int32 \n');

fprintf(fid1,'setrh r22, #0x4444 \n');%mlpx_selc
fprintf(fid1,'setrh r23, #0x0000 \n');%rshift_mode
fprintf(fid1,'setrl r24, #0x5442 \n');
fprintf(fid1,'setrh r24, #0x5442 \n');
fprintf(fid1,'setrl r25, #0x5442 \n');
fprintf(fid1,'setrh r25, #0x5442 \n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');%api_type
fprintf(fid1,'cmp r7, #0 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'cmp r7, #0x100 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'setrl r26, #0x5410 \n');%other,int8 1*4+1,1*4+0,0*4+1,0
fprintf(fid1,'setrl r27, #0x1 \n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrl r26, #0x5000 \n');%mul/scale,int8 1*4+1,0*4+0,0*4+0,0
fprintf(fid1,'setrl r27, #0x0 \n');
fprintf(fid1,'b __branch_end \n');

fprintf(fid1,'__branch_int16: \n');
fprintf(fid1,'setrh r22, #0x2424 \n');
fprintf(fid1,'setrh r23, #0x0010 \n');
fprintf(fid1,'setrl r24, #0x5542 \n');
fprintf(fid1,'setrh r24, #0x29C3 \n');
fprintf(fid1,'setrl r25, #0x5542 \n');
fprintf(fid1,'setrh r25, #0x29C3 \n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');%api_type
fprintf(fid1,'cmp r7, #0 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'cmp r7, #0x100 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'setrl r26, #0x5421 \n');%other,int16 1*4+1,1*4+0,0*4+2,1
fprintf(fid1,'setrl r27, #0x1 \n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrl r26, #0x5011 \n');%mul/scale,int16 1*4+1,0*4+0,0*4+1,1
fprintf(fid1,'setrl r27, #0x0 \n');
fprintf(fid1,'b __branch_end \n');

fprintf(fid1,'__branch_int32: \n');
fprintf(fid1,'setrh r22, #0x2525 \n');
fprintf(fid1,'setrh r23, #0x0020 \n');
fprintf(fid1,'setrl r24, #0x557E \n');
fprintf(fid1,'setrh r24, #0x29FF \n');
fprintf(fid1,'setrl r25, #0x557E \n');
fprintf(fid1,'setrh r25, #0x29FF \n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');%api_type
fprintf(fid1,'cmp r7, #0 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'cmp r7, #0x100 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'setrl r26, #0x5422 \n');%other,int32 1*4+1,1*4+0,0*4+2,2
fprintf(fid1,'setrl r27, #0x1 \n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrl r26, #0x5012 \n');%mul/scale,int32 1*4+1,0*4+0,0*4+1,2
fprintf(fid1,'setrl r27, #0x0 \n');

fprintf(fid1,'__branch_end: \n');
fprintf(fid1,'setrh r27, #0 \n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0x1 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'cmp r7, #0x2 \n');
fprintf(fid1,'beq #8 \n');
fprintf(fid1,'b #16 \n');
fprintf(fid1,'mov r7, r6 \n');%i8
fprintf(fid1,'lsr r7, #16 \n');
fprintf(fid1,'andl r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0x1 \n');
fprintf(fid1,'beq __branch_i8o8 \n');%o8
fprintf(fid1,'b __branch_i8o16 \n');%o16
fprintf(fid1,'mov r7, r6 \n');%i16
fprintf(fid1,'lsr r7, #16 \n');
fprintf(fid1,'andl r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0x1 \n');
fprintf(fid1,'beq __branch_i16o8 \n');%o8
fprintf(fid1,'cmp r7, #0x2 \n');
fprintf(fid1,'beq __branch_i16o16 \n');%o16
fprintf(fid1,'cmp r7, #0x3 \n');
fprintf(fid1,'beq __branch_i16o32 \n');%o32
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'lsr r7, #16 \n');
fprintf(fid1,'andl r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0x1 \n');
fprintf(fid1,'beq __branch_i32o8 \n');
fprintf(fid1,'cmp r7, #0x2 \n');
fprintf(fid1,'beq __branch_i32o16 \n');
fprintf(fid1,'cmp r7, #0x3 \n');
fprintf(fid1,'beq __branch_i32o32 \n');
fprintf(fid1,'b __branch_i32o64 \n');

fprintf(fid1,'__branch_i8o8: \n');
fprintf(fid1,'setrh r26, #0x0001 \n');% 0,0,1
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=4,outlayer-mode=1 \n');
fprintf(fid1,'b __iowr_config_begin \n');

fprintf(fid1,'__branch_i8o16: \n');
fprintf(fid1,'setrh r26, #0x0011 \n');% 0,1,1
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=4,outlayer-mode=0 \n');
fprintf(fid1,'b __iowr_config_begin \n');

fprintf(fid1,'__branch_i16o8: \n');
fprintf(fid1,'setrh r26, #0x0102 \n'); 1,0,2
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=3,outlayer-mode=2 \n');
fprintf(fid1,'b __iowr_config_begin \n');

fprintf(fid1,'__branch_i16o16: \n');
fprintf(fid1,'setrh r26, #0x0112 \n'); 1,1,2
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=3,outlayer-mode=1 \n');
fprintf(fid1,'b __iowr_config_begin \n');

fprintf(fid1,'__branch_i16o32: \n');
fprintf(fid1,'setrh r26, #0x0122 \n'); 1,2,2
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=3,outlayer-mode=0 \n');
fprintf(fid1,'b __iowr_config_begin \n');

fprintf(fid1,'__branch_i32o8: \n');
fprintf(fid1,'setrh r26, #0x0103 \n');%1,0,3
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=3 \n');
fprintf(fid1,'b __iowr_config_begin \n');

fprintf(fid1,'__branch_i32o16: \n');
fprintf(fid1,'setrh r26, #0x0113 \n');%1,1,3
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=2 \n');
fprintf(fid1,'b __iowr_config_begin \n');

fprintf(fid1,'__branch_i32o32: \n');
fprintf(fid1,'setrh r26, #0x0123 \n');%1,2,3
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1 \n');
fprintf(fid1,'b __iowr_config_begin \n');

fprintf(fid1,'__branch_i32o64: \n');
fprintf(fid1,'setrh r26, #0x0133 \n');%1,3,3
fprintf(fid1,'dprc intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=0 \n');
fprintf(fid1,'b __iowr_config_begin \n');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf(fid1,'__iowr_config_begin: \n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setr  r20,#%d   //address \n',o_addr);
fprintf(fid1,'mov r20,r4 \n');
%fprintf(fid1,'setr  r18,#%d   //channel length low  16bit\n',ou_num);
fprintf(fid1,'mov r7,r6 \n');
fprintf(fid1,'lsr r7,#16 \n');
fprintf(fid1,'and r7,#0xFF \n');
fprintf(fid1,'cmp r7,#0x2 \n');
fprintf(fid1,'beq #8 \n');
fprintf(fid1,'cmp r7,#0x3 \n');
fprintf(fid1,'beq #10 \n');
fprintf(fid1,'cmp r7,#0x4 \n');
fprintf(fid1,'beq #12 \n');
fprintf(fid1,'mov r18,r5 \n');
fprintf(fid1,'lsr r18,#8 \n');
fprintf(fid1,'b #12 \n');
fprintf(fid1,'mov r18,r5 \n');
fprintf(fid1,'lsr r18,#7 \n');
fprintf(fid1,'andl r18,#0xFFFE \n');
fprintf(fid1,'b #8 \n');
fprintf(fid1,'mov r18,r5 \n');
fprintf(fid1,'lsr r18,#6 \n');
fprintf(fid1,'andl r18,#0xFFFC \n');
fprintf(fid1,'b #4 \n');
fprintf(fid1,'mov r18, r5 \n');
fprintf(fid1,'lsr r18,#5 \n');
fprintf(fid1,'andl r18,#0xFFF8 \n');
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setr  r21,#0    //interval \n');
%fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);iow_bw=128*o_precision/i_precision;
fprintf(fid1,'mov r7,r6 \n');
fprintf(fid1,'mov r1,r6 \n');
fprintf(fid1,'and r1,#0xFF \n');
fprintf(fid1,'lsr r7,#16 \n');
fprintf(fid1,'and r7,#0xFF \n');
fprintf(fid1,'cmp r1, r7 \n');
fprintf(fid1,'beq __same_input_output \n');%i_precision==o_precision
fprintf(fid1,'cmp r1, #0x01 \n');
fprintf(fid1,'beq __branch_i8 \n');%i_precision==Int8
fprintf(fid1,'cmp r1, #0x02 \n');
fprintf(fid1,'beq __branch_i16 \n');%i_precision==Int16

fprintf(fid1,'cmp r7, #0x01 \n');
fprintf(fid1,'beq __factor1/4 \n');%i_precision==Int32,o_precision==Int8
fprintf(fid1,'cmp r7, #0x02 \n');
fprintf(fid1,'beq __factor1/2 \n');
fprintf(fid1,'cmp r7, #0x04 \n');
fprintf(fid1,'beq __factor2 \n');

fprintf(fid1,'__branch_i8: \n');
fprintf(fid1,'cmp r7, #0x02 \n');
fprintf(fid1,'beq __factor2 \n');%i_precision==Int8,o_precision==Int16
fprintf(fid1,'cmp r7, #0x03 \n');
fprintf(fid1,'beq __factor4 \n');

fprintf(fid1,'__branch_i16: \n');
fprintf(fid1,'cmp r7, #0x01 \n');
fprintf(fid1,'beq __factor1/2 \n');%i_precision==Int8,o_precision==Int16
fprintf(fid1,'cmp r7, #0x03 \n');
fprintf(fid1,'beq __factor2 \n');

fprintf(fid1,'__factor1/4: \n');
fprintf(fid1,'iowr bw=32bit,ch3=0,ch2=0,ch1=0,ch0=1 \n')
fprintf(fid1,'b __iowr_config_end \n');

fprintf(fid1,'__factor1/2: \n');
fprintf(fid1,'iowr bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1 \n');
fprintf(fid1,'b __iowr_config_end \n');

fprintf(fid1,'__same_input_output: \n');
fprintf(fid1,'iowr bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1 \n');
fprintf(fid1,'b __iowr_config_end \n');

fprintf(fid1,'__factor2: \n');
fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1 \n');
fprintf(fid1,'b __iowr_config_end \n');

fprintf(fid1,'__factor4: \n');
fprintf(fid1,'iowr bw=512bit,ch3=0,ch2=0,ch1=0,ch0=1 \n');
fprintf(fid1,'b __iowr_config_end \n');

%if(p0_in_flash && (strcmp(cfg_check_type,'vector_offset') || strcmp(cfg_check_type,'vector_scale')))
%  fprintf(fid1,'init start-busrd,start-pe,start-iowr\n');
%  fprintf(fid1,'wait iowr,pe,busrd\n');
%lse
%  fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
%  fprintf(fid1,'wait iowr,pe,master0\n');
%end
fprintf(fid1,'__iowr_config_end: \n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'lsr r7, #24 \n');
fprintf(fid1,'cmp r7, #0x0 \n');
fprintf(fid1,'beq #11 \n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x100 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'cmp r7, #0x400 \n');
fprintf(fid1,'beq #2 \n');
fprintf(fid1,'b #4 \n');
fprintf(fid1,'init start-busrd,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,busrd\n');
fprintf(fid1,'b # 3\n');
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



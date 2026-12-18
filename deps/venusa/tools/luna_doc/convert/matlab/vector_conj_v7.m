function vector_conj_cmd(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_precision    = 16;
o_precision    = 16;
i_addr_p0      = 0;
i_addr_p1      = 0x18000;
o_addr         = 0x30000;
cfg_shift_type = 0;
cfg_shift      = 3;
cfg_size       = 4096;


cfg_check_type = {'vector_conj'};
id=1;

p0_in_flash = 0;

%case_name   = cfg_check_type{id};

%%switch (cfg_check_type)
%%    case 'vector_conj'
%%        ou_data_shift          =  in_data_p0;
%%        ou_data_shift(2:2:end) =  -ou_data_shift(2:2:end);
%%end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
if(o_precision > i_precision)
  rd256bit_en = 0;
else
  rd256bit_en = 1;
end

if(rd256bit_en && p0_in_flash==0)
  inband = 256;
  inband_w = 1;
else
  inband = 128;
  inband_w = 0;
end
ou_num = 2*cfg_size * o_precision/8;
in_num = ceil(2*cfg_size * i_precision /inband);    
in_mask= mod (2*cfg_size * i_precision, inband)/8;

iow_bw=inband*o_precision/i_precision;

com_shift = cfg_shift+64*cfg_shift_type;
switch(i_precision)
    case  8
        dp_c        = 0;
        dp_h        = 0;
        dp_w        = 0;
        sign_mode   = 0;
        phase_mode  = 0;
%%      inband_w    = 0;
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
        const1 = 1 + (2^8-1)*(2^8) + 1*2^16 + (2^8-1)*(2^24);
        const2 = const1;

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
%%      inband_w    = 0;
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
        const1 = 1 + (2^16 - 1)*(2^16);
        const2 = const1;
        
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
%%      inband_w    = 0;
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
        const1 = 1;
        const2 = 2^32 - 1;
        intg_net    = 2;
        intg_mode   = 2;
        cnt_t       = 1; 
        rshift_mode = 2;
        in_dtype    = 3;
        outp_mode   = 6-log2(o_precision);
end



l0_mode   = 0;
cnt0_value = in_num;

%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%
%fid1= fopen('../../assembler/test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3,hub\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'setr r8,  #0x%x   \n',const1);
fprintf(fid1,'setr r9,  #0x%x   \n',const2);
fprintf(fid1,'setr r10, #0x%x   \n',const1);
fprintf(fid1,'setr r11, #0x%x   \n',const2);
if(p0_in_flash)
  fprintf(fid1,'mnts sel=pe,row=bs,col=bs\n');
else
  fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p1\n');
  fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=reg4\n');
  fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
end
fprintf(fid1,'mnts sel=iowr,din=pe\n');

fprintf(fid1,'//-------------- busrd/master config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
if(p0_in_flash)
  fprintf(fid1,'setr r8, #%d\n',i_addr_p0);
  fprintf(fid1,'setr r12, #%d\n',2*cfg_size*i_precision/8);
  fprintf(fid1,'setrl r13, #1 \n');
  fprintf(fid1,'setrh r13, #1 \n');
  %%fprintf(fid1,'ares mode=busrd,cfg=1,ahb_param=%d\n',ahb_param);
  fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=0,reset=0,mode=1,en=1\n');
else
  fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
  if(rd256bit_en)
    fprintf(fid1,'setrl r10,#32    //SADDR\n');
    fprintf(fid1,'setrh r17,#%d                \n',0*2^13);
  else
    fprintf(fid1,'setrl r10,#16    //SADDR\n');
    fprintf(fid1,'setrh r17,#%d                \n',1*2^13);  
  end
  fprintf(fid1,'setr r20,#%d   //P0-BASEADDR\n',i_addr_p0);
  fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
  fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
  fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
  fprintf(fid1,'setr r15,#%d                \n',in_mask*2^12);
  fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
  if(rd256bit_en)
    fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1,dcl2\n');
  else
  end
end
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setrl r22, #0x%x       // SIGN_SELC \n',sign_selc);
fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0x00%x0    // SHIFT_MODE \n',rshift_mode);
fprintf(fid1,'setrl r23, #0x%x       // SHIFT_VALUE\n',com_shift);
fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x%x%x%x%x // SIGN_DET\n',bs_r*4+bs_l,aux_mode*4+l0_mode,inband_w*4+phase_mode,sign_mode);    
fprintf(fid1,'setrh r26, #0x0%x%x%x             \n',cnt_t,log2(o_precision)-3,in_dtype);
fprintf(fid1,'setrl r27, #0x%x       // INTEGR LENGTH\n',integr_len);
fprintf(fid1,'setrh r27, #0          // INTEGR LENGTH\n');
fprintf(fid1,'dprc  intgnet=%d,comshift=0,outlayer=1,intgnet-mode=%d,outlayer-mode=%d\n',intg_net,intg_mode,outp_mode);

fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr r20,#%d   //address low  16bit\n',o_addr);
fprintf(fid1,'setr r18,#%d   //channel length \n',ou_num);
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setr r21,#0    //interval \n');
fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
if(p0_in_flash)
  fprintf(fid1,'init start-busrd,start-pe,start-iowr\n');
  fprintf(fid1,'wait iowr,pe,busrd\n');
else
  fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
  fprintf(fid1,'wait iowr,pe,master0\n');
end
%fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0, #0\n');
fprintf(fid1,'bl lr\n');
fclose(fid1);

%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%




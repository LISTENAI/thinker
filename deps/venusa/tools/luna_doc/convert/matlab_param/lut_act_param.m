function lut_act_param(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% offset config %%
%%%%%%%%%%%%%%%%%%%%%%

i_addr_offset   = 0;
o_addr_offset   = 4;
cfg_size_offset = 8;
act_type_offset = 12;

src_sel_offset  = 16;
i_precision_offset = 20;
o_precision_offset = 24;
cfg_shift_offset = 28;

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
%i_addr   = 178     ;
%cfg_size = 187     ;%point number

%o_addr   = 127      ;

%act_type = 2      ;% 0:sigmoid  1:tanh  2:swish  3:gelu 

%src_sel  = 0      ;% 0: in sharememory
                   % 1: in flash
%i_precision   = 32 ;%%only support 32bit
%o_precision   = 16 ;%%support 8/16/32bit
%cfg_shift     = 16;%% configure to match o_precision
%case_name = 'lut';
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%in_num = ceil(cfg_size * i_precision /128);
%in_mask= mod (cfg_size * i_precision, 128)/8;
%iow_bw = 128*o_precision/i_precision;
%r8_value_low = in_num;
%ou_num = cfg_size * o_precision/8;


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

intg_net    = 2;
intg_mode   = 2;
cnt_t       = 1; 
rshift_mode = 2;
in_dtype    = 3;
%outp_mode   = 6-log2(o_precision);
bias_shift  = 2+1*8; % interleave=1
l0_mode   = 0;
%com_shift = 27+cfg_shift+64*1;%%
com_shift = 27+0+64*1;%%

hprot       = 0*(2^15);%[18:15]
hmasterlock = 0*(2^14);%[14]
huser       = 0*(2^11);%[13:11]
huser_en    = 0*(2^10);%[10]
hburst      = 2*(2^7);%[9:7]  0:signle 1:incr 2:fix4 3:fix8 4:fix16
hburst_len  = 5*(2^0);%[6:0]

ahb_param = hprot + hmasterlock + huser + huser_en + hburst + hburst_len;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%




%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%

%fid1= fopen('../../assembler/test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);

fprintf(fid1,'rst sel=reset,pecore,regtab1,regtab2,regtab3,hub\n');
fprintf(fid1,'//-------------- connect -----------------\n');

fprintf(fid1,'ldro r7,r0,#%d\n', src_sel_offset);
fprintf(fid1,'cmp r7,#0\n');
fprintf(fid1,'beq __connect_src_sel_0\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'beq __connect_src_sel_1\n');

%if(src_sel==0)
  fprintf(fid1,'__connect_src_sel_0:\n');
  fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
  fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
  fprintf(fid1,'mnts sel=act,din=m0l\n');
  fprintf(fid1,'b __connect_src_sel_exit\n');
%else
  fprintf(fid1,'__connect_src_sel_1:\n');
  fprintf(fid1,'mnts sel=act,din=bs\n');
  %fprintf(fid1,'b __connect_src_sel_exit\n');
%end

fprintf(fid1,'__connect_src_sel_exit:\n');

fprintf(fid1,'mnts sel=pe,row=ac,col=ac\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');

fprintf(fid1,'//-------------- busrd/master config ---------------\n');

fprintf(fid1,'ldro r7,r0,#%d\n', src_sel_offset);
fprintf(fid1,'cmp r7,#0\n');
fprintf(fid1,'beq __mster0_src_sel_0\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'beq __mster0_src_sel_1\n');

%if(src_sel==0)
  fprintf(fid1,'__mster0_src_sel_0:\n');
  %fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
  % in_num = ceil(cfg_size * 32 /128);
  % r8_value_low = in_num;

  fprintf(fid1,'ldro r7,r0,#%d\n', cfg_size_offset);
  fprintf(fid1,'lsl r7,#5\n');
  fprintf(fid1,'add r7,#127\n');
  fprintf(fid1,'lsr r7,#7\n');
  fprintf(fid1,'movl r8,r7\n');

  fprintf(fid1,'setrl r10,#16   //SADDR\n');
  %fprintf(fid1,'setr  r20,#%d   \n',i_addr);

  fprintf(fid1,'ldro r20,r0,#%d\n', i_addr_offset);
  fprintf(fid1,'andm r20,#0x7fff\n');

  fprintf(fid1,'setrh r17,#%d  //\n',1*2^12);
  %fprintf(fid1,'setrh r18,#%d  //\n',act_type);
  
  fprintf(fid1,'ldro r7,r0,#%d\n', act_type_offset);
  fprintf(fid1,'movh r18,r7\n');

  fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
  fprintf(fid1,'ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
  fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
  %in_mask= mod (cfg_size * i_precision, 128)/8;
  %fprintf(fid1,'setrl r15,#%d                \n',mod(in_mask*2^12,2^16));
  %fprintf(fid1,'setrh r15,#%d                \n',floor(in_mask*2^12/2^16));

  fprintf(fid1,'ldro r7,r0,#%d\n', cfg_size_offset);
  fprintf(fid1,'lsl r7,#5\n');
  fprintf(fid1,'and r7,#127\n'); 
  fprintf(fid1,'lsr r7,#3\n');

  fprintf(fid1,'lsl r7,#12\n');
  fprintf(fid1,'mov r15,r7\n');

  fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour3\n');
  fprintf(fid1,'b __mster0_src_sel_exit\n');
%else
  fprintf(fid1,'__mster0_src_sel_1:\n');
  %fprintf(fid1,'setr  r8,  #%d\n',i_addr);
  fprintf(fid1,'ldro r8,r0,#%d\n', i_addr_offset);
  fprintf(fid1,'andm r8,#0x7fff\n');
  %fprintf(fid1,'setr r12, #%d\n',cfg_size*i_precision/8);
  fprintf(fid1,'ldro r7,r0,#%d\n', cfg_size_offset);
  fprintf(fid1,'ldro r6,r0,#%d\n', i_precision_offset);
  fprintf(fid1,'and r6,#0xff\n');
  fprintf(fid1,'mul r7,r6\n');
  fprintf(fid1,'lsr r7,#3\n');
  fprintf(fid1,'mov r12,r7\n');

  fprintf(fid1,'setrl r13, #1 \n');
  fprintf(fid1,'setrh r13, #1 \n');
  %fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=%d,idle=0,refresh=0,reset=0,mode=1,en=1\n',act_type);
  
  fprintf(fid1,'ldro r7,r0,#%d\n', act_type_offset);
  fprintf(fid1,'cmp r7,#0\n');
  fprintf(fid1,'beq __busrd_act_type_0\n');
  fprintf(fid1,'cmp r7,#1\n');
  fprintf(fid1,'beq __busrd_act_type_1\n');
  fprintf(fid1,'cmp r7,#2\n');
  fprintf(fid1,'beq __busrd_act_type_2\n');
  fprintf(fid1,'cmp r7,#3\n');
  fprintf(fid1,'beq __busrd_act_type_3\n'); 

  %if(act_type==0)
    fprintf(fid1,'__busrd_act_type_0:\n');
    act_type = 0;
    fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=%d,idle=1,refresh=0,reset=0,mode=1,en=1\n',act_type);
    fprintf(fid1,'b __mster0_src_sel_exit\n');
  %elseif(act_type==1)
    fprintf(fid1,'__busrd_act_type_1:\n');
    act_type = 1;
    fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=%d,idle=1,refresh=0,reset=0,mode=1,en=1\n',act_type);
    fprintf(fid1,'b __mster0_src_sel_exit\n');
  %elseif(act_type==2)
    fprintf(fid1,'__busrd_act_type_2:\n');
    act_type = 2;
    fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=%d,idle=1,refresh=0,reset=0,mode=1,en=1\n',act_type);
    fprintf(fid1,'b __mster0_src_sel_exit\n');
  %elseif(act_type==3)
    fprintf(fid1,'__busrd_act_type_3:\n');
    act_type = 3;
    fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=%d,idle=1,refresh=0,reset=0,mode=1,en=1\n',act_type);
    fprintf(fid1,'b __mster0_src_sel_exit\n');

  %fprintf(fid1,'__busrd_act_type_exit:\n');

  
  %fprintf(fid1,'b __mster0_src_sel_exit\n');
%end
fprintf(fid1,'__mster0_src_sel_exit:\n');

fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setrl r22, #0x%x       // SIGN_SELC \n',sign_selc);
fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0x%x0%x0   // SHIFT_MODE \n',bias_shift,rshift_mode);
fprintf(fid1,'setrl r23, #0x%x       // SHIFT_VALUE\n',com_shift);
fprintf(fid1,'ldro r7,r0,#%d\n', cfg_shift_offset);
fprintf(fid1,'add r23,r7\n');

fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x%x%x%x%x // SIGN_DET\n',bs_r*4+bs_l,aux_mode*4+l0_mode+2,inband_w*4+phase_mode,sign_mode);    
%fprintf(fid1,'setrh r26, #0x0%x%x%x             \n',cnt_t,log2(o_precision)-3,in_dtype);

fprintf(fid1,'setrh r26, #0x0%x%x%x             \n',cnt_t,0,in_dtype);
fprintf(fid1,'ldro r7,r0,#%d\n', o_precision_offset);
fprintf(fid1,'lsr r7,#16\n');
fprintf(fid1,'sub r7,#3\n');
fprintf(fid1,'lsl r7,#20\n');
fprintf(fid1,'orr r26,r7\n');

fprintf(fid1,'setrl r27, #0x%x       // INTEGR LENGTH\n',integr_len);
fprintf(fid1,'setrh r27, #0          // INTEGR LENGTH\n');




%fprintf(fid1,'dprc  intgnet=%d,comshift=0,outlayer=1,intgnet-mode=%d,outlayer-mode=%d\n',intg_net,intg_mode,outp_mode);

fprintf(fid1,'ldro r7,r0,#%d\n', o_precision_offset);
fprintf(fid1,'and r7,#0xff\n');
fprintf(fid1,'cmp r7,#8\n');
fprintf(fid1,'beq __dprc_outlayer1_o_precision_8\n');
fprintf(fid1,'cmp r7,#16\n');
fprintf(fid1,'beq __dprc_outlayer1_o_precision_16\n');
fprintf(fid1,'cmp r7,#32\n');
fprintf(fid1,'beq __dprc_outlayer1_o_precision_32\n');

%if(o_precision==8)
	outp_mode   = 6-log2(8);
	fprintf(fid1,'__dprc_outlayer1_o_precision_8:\n');
	fprintf(fid1,'dprc  intgnet=%d,comshift=0,outlayer=1,intgnet-mode=%d,outlayer-mode=%d\n',intg_net,intg_mode,outp_mode);
	fprintf(fid1,'b __dprc_outlayer1_o_precision_exit\n');
%if(o_precision==16)
	outp_mode   = 6-log2(16);
	fprintf(fid1,'__dprc_outlayer1_o_precision_16:\n');
	fprintf(fid1,'dprc  intgnet=%d,comshift=0,outlayer=1,intgnet-mode=%d,outlayer-mode=%d\n',intg_net,intg_mode,outp_mode);
	fprintf(fid1,'b __dprc_outlayer1_o_precision_exit\n');
%else
	outp_mode   = 6-log2(32);
	fprintf(fid1,'__dprc_outlayer1_o_precision_32:\n');
	fprintf(fid1,'dprc  intgnet=%d,comshift=0,outlayer=1,intgnet-mode=%d,outlayer-mode=%d\n',intg_net,intg_mode,outp_mode);
	%fprintf(fid1,'b __dprc_outlayer1_o_precision_exit\n');
%end

fprintf(fid1,'__dprc_outlayer1_o_precision_exit:\n');

fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setr  r20,#%d   //address \n',o_addr);
fprintf(fid1,'ldro r20,r0,#%d\n', o_addr_offset)
%fprintf(fid1,'setr  r18,#%d   //channel length low  16bit\n',ou_num);
%ou_num = cfg_size * o_precision/8;
fprintf(fid1,'ldro r7,r0,#%d\n', cfg_size_offset);
fprintf(fid1,'ldro r6,r0,#%d\n', o_precision_offset);
fprintf(fid1,'and r6,#0xff\n');
fprintf(fid1,'mul r7,r6\n');
fprintf(fid1,'lsr r7,#3\n');
fprintf(fid1,'mov r18,r7\n');

fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setr  r21,#0    //interval \n');

%iow_bw = 128*o_precision/i_precision;
fprintf(fid1,'mov r7,#128\n');
fprintf(fid1,'ldro r6,r0,#%d\n', o_precision_offset);
fprintf(fid1,'lsr r6,#16\n');
fprintf(fid1,'lsl r7,r6\n');

fprintf(fid1,'ldro r6,r0,#%d\n', i_precision_offset);
fprintf(fid1,'lsr r6,#16\n');
fprintf(fid1,'lsr r7,r6\n');


%fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
fprintf(fid1,'cmp r7,#32\n');
fprintf(fid1,'beq __iowr_iow_bw_32\n');
fprintf(fid1,'cmp r7,#64\n');
fprintf(fid1,'beq __iowr_iow_bw_64\n');
fprintf(fid1,'cmp r7,#128\n');
fprintf(fid1,'beq __iowr_iow_bw_128\n');
fprintf(fid1,'cmp r7,#256\n');
fprintf(fid1,'beq __iowr_iow_bw_256\n');

%if(iow_bw==32)
  fprintf(fid1,'__iowr_iow_bw_32:\n');
  fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',32);
  fprintf(fid1,'b __iowr_iow_bw_exit\n');
%elif(iow_bw==64)
  fprintf(fid1,'__iowr_iow_bw_64:\n');
  fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',64);
  fprintf(fid1,'b __iowr_iow_bw_exit\n');
%elif(iow_bw==128)
  fprintf(fid1,'__iowr_iow_bw_128:\n');
  fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',128);
  fprintf(fid1,'b __iowr_iow_bw_exit\n');
%elif(iow_bw==256)
  fprintf(fid1,'__iowr_iow_bw_256:\n');
  fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',256);
  %fprintf(fid1,'b __iowr_iow_bw_exit\n');
%end 
fprintf(fid1,'__iowr_iow_bw_exit:\n');

fprintf(fid1,'ldro r7,r0,#%d\n', src_sel_offset);
fprintf(fid1,'cmp r7,#0\n');
fprintf(fid1,'beq __iowr_src_sel_0\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'beq __iowr_src_sel_1\n');

%if(src_sel==0)
  fprintf(fid1,'__iowr_src_sel_0:\n');
  fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
  fprintf(fid1,'wait iowr,pe,master0\n');
  fprintf(fid1,'b __iowr_src_sel_exit\n');
%else
  fprintf(fid1,'__iowr_src_sel_1:\n');
  fprintf(fid1,'init start-busrd,start-pe,start-iowr\n');
  fprintf(fid1,'wait iowr,pe,busrd\n');
  %fprintf(fid1,'b __iowr_src_sel_exit\n');
%end
fprintf(fid1,'__iowr_src_sel_exit:\n');

%fprintf(fid1,'wait interrupt\n');
%fprintf(fid1,'mov r0, #0\n');
%fprintf(fid1,'bl lr\n');

fprintf(fid1,'ldro r7,r0,#%d\n',i_addr_offset);
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');

fclose(fid1);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
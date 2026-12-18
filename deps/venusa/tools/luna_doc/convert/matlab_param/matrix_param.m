function matrix_param(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_addr_m0   = 0;
i_addr_m1   = 96*1024;

i_bias_addr	=0 ;

o_addr      = 2*96*1024;

M           = 9;
N           = 25;
L           = 8;


bias_en     = 0;
bias_dtype  = '16bit'; % 32bit
bias_format = 'col-align'; % row-align
%bias_format = 'row-align';
bias_shift  = 1 ; % 0 16 32 48 %

m0_bit4_en  = 0;
m1_bit4_en  = 0;

i_precision = 8;%when bit4_en=1,must be 8
i_interval0= N*i_precision/8;
i_interval1= L*i_precision/8;
% i_interval0 = 20600;
% i_interval1= 9572;


o_precision = 32;
o_interval = L*o_precision/8;
% o_interval = 344;

if(o_interval<L*o_precision/8)
    error('wrong o_interval\n');
end

o_rshift    = 0;

%in matlab simulation, only support all=0 or all=1
ahb_en      = 0;
m0_in_flash = ahb_en;
m1_in_flash = ahb_en;
bias_in_flash = ahb_en;


bias_format2master = 0;
bias_dtype2master = 0;
switch [bias_dtype bias_format]
    case ['32bit','row-align'] 
        bias_dtype2master = 0;
        bias_format2master= 0;
    case ['16bit','row-align']
        bias_dtype2master = 1;
        bias_format2master= 0;
    case ['16bit','col-align']
        bias_dtype2master = 1;
        bias_format2master= 1;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
switch(i_precision)
  case 8
      s_cnt = 0;    %same with 16/32 precision
	  t_cnt = 0;
      r_cnt = 0;                         %cnt2
      h_cnt = ceil(N/8);                 %cnt4 for left matrix col cnt or right matrix row cnt
      l_cnt = 4;                         %cnt5 for every point output hold
      m_cnt = ceil(L/8);                 %cnt6 for right matrix col cnt
      if(h_cnt>=8)
        n_cnt = 0;                 %cnt7 for every line output hold
      else
        n_cnt = 8-h_cnt;           %cnt7 for every line output hold
      end
      o_cnt = ceil(M/4);                 %cnt8 for left matrix row cnt
      r_addr= 1;                         %for p0 cnt4 start addr 
      h_addr= ceil(N/8);                 %for p0 cnt8 start addr and p1 cnt6 start addr
      l_addr= ceil(N/8);                 %for p1 cnt2 start addr
      m_addr= 1;                         %for p1 cnt4 start addr
      dp_w  = 1;
      dp_c  = 1;
      dp_h  = 2;
      inband_w   = 2;
      phase_mode = 0;
      sign_mode  = 0;
      cnt_t = 0; 
      shift = o_rshift;
  case 16
      s_cnt = 2;                         %cnt0
      t_cnt = 0;
      r_cnt = 2;                         %cnt2
      h_cnt = ceil(N/8);                 %cnt4 for left matrix col cnt or right matrix row cnt
      l_cnt = 1;                         %cnt5 for every point output hold
      m_cnt = ceil(L/8);                 %cnt6 for right matrix col cnt
      if(h_cnt>=4)
        n_cnt = 0;                 %cnt7 for every line output hold
      else
        n_cnt = 4-h_cnt;           %cnt7 for every line output hold
      end
      o_cnt = ceil(M/4);                 %cnt8 for left matrix row cnt
      r_addr= 2;                         %for p0 cnt4 start addr 
      h_addr= ceil(N/8)*2;               %for p0 cnt8 start addr and p1 cnt6 start addr
      l_addr= ceil(N/8);                 %for p1 cnt2 start addr
      m_addr= 1;                         %for p1 cnt4 start addr
      dp_w  = 1;
      dp_c  = 1;
      dp_h  = 2;
      inband_w   = 2;
      phase_mode = 0;
      sign_mode  = 1;
      cnt_t = 5; 
      shift = o_rshift;
  case 32
      s_cnt = 4;                         %cnt0
      t_cnt = 0;
      r_cnt = 4;                         %cnt2
      h_cnt = ceil(N/8);                 %cnt4 for left matrix col cnt or right matrix row cnt
      l_cnt = 0;                         %cnt5 for every point output hold
      m_cnt = ceil(L/8);                 %cnt6 for right matrix col cnt
      n_cnt = 0;                         %cnt7 for every line output hold
      o_cnt = ceil(M/4);                 %cnt8 for left matrix row cnt
      r_addr= 4;                         %for p0 cnt4 start addr 
      h_addr= ceil(N/8)*4;               %for p0 cnt8 start addr and p1 cnt6 start addr
      l_addr= ceil(N/8);                 %for p1 cnt2 start addr
      m_addr= 1;                         %for p1 cnt4 start addr
      dp_w  = 1;
      dp_c  = 1;
      dp_h  = 2;
      inband_w   = 2;
      phase_mode = 0;
      sign_mode  = 2;
      cnt_t = 15; 
      shift = o_rshift;
end

switch(i_precision)
   case 8
        p0_rota_l = 2;
        p0_rota_h = 2;
        p1_rota_l = 512;
        p1_rota_h = 512;
   case 16
        p0_rota_l = 2;
        p0_rota_h = 3;
        p1_rota_l = 512;
        p1_rota_h = 768;
   case 32
        p0_rota_l = 2;
        p0_rota_h = 4;
        p1_rota_l = 512;
        p1_rota_h = 1024;
end

%io_wr last_valid_bypass config
l_mod = mod(L, 8);
if(l_mod~=0 && l_mod<=4)
  iowr_last_vld_bp = 1;
else
  iowr_last_vld_bp = 0;
end

%AHB master parameter%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
hprot       = 0*(2^15);%[18:15]
hmasterlock = 0*(2^14);%[14]
huser       = 0*(2^11);%[13:11]
huser_en    = 0*(2^10);%[10]
hburst      = 2*(2^7);%[9:7]  0:signle 1:incr 2:fix4 3:fix8 4:fix16
hburst_len  = 5*(2^0);%[6:0]

ahb_param = hprot + hmasterlock + huser + huser_en + hburst + hburst_len;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%offset parameter%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

offset = 0;

i_addr_m0_offset = offset; offset += 4;
i_addr_m1_offset = offset; offset += 4;
i_addr_bias_offset = offset; offset += 4;  
o_addr_offset = offset; offset += 4;
M_offset = offset; offset += 4;
N_offset = offset; offset += 4;   
L_offset = offset; offset += 4;
i_interval0_offset = offset; offset += 4; 
i_interval1_offset = offset; offset += 4;
o_interval_offset = offset; offset += 4; 

i_precision_offset = offset; offset += 4;
o_precision_offset = offset; offset += 4;
m0_in_flash_offset = offset; offset += 4;
m0_bit4_en_offset = offset; offset += 4;
m1_in_flash_offset = offset; offset += 4;
m1_bit4_en_offset = offset; offset += 4;
bias_en_offset = offset; offset += 4;
bias_in_flash_offset = offset; offset += 4;

loop_num_0_offset = offset; offset += 4;
loop_num_1_offset = offset; offset += 4; 
i_addr_m0_inc_offset = offset; offset += 4;
i_addr_m1_inc_offset = offset; offset += 4;
o_addr_inc_0_offset = offset; offset += 4;
o_addr_inc_1_offset = offset; offset += 4; 
i_addr_bias_inc_offset = offset; offset += 4; 	
i_addr_bias_inc2_offset = offset; offset += 4;

LL_dstm0_slave0_r18_offset = offset; offset += 4;
LL_dstm0_slave0_r19_offset = offset; offset += 4;
LL_ares_burst_r8_offset = offset; offset += 4;
LL_ares_burst_r9_offset = offset; offset += 4;
LL_ares_burst_r13_offset = offset; offset += 4;
LL_ares_burst_r12_offset = offset; offset += 4;

LR_dstm0_slave0_r18_offset = offset; offset += 4;
LR_dstm0_slave0_r19_offset = offset; offset += 4;
LR_ares_burst_r8_offset = offset; offset += 4;
LR_ares_burst_r9_offset = offset; offset += 4;
LR_ares_burst_r13_offset = offset; offset += 4;
LR_ares_burst_r12_offset = offset; offset += 4;

CC_master0_select0_row0_r8_offset = offset; offset += 4;
CC_master0_select0_row0_r9_offset = offset; offset += 4;
CC_master0_select0_row1_r8_offset = offset; offset += 4;
CC_master0_select0_row1_r9_offset = offset; offset += 4;
CC_master0_select0_row2_r8_offset = offset; offset += 4;
CC_master0_select2_0_r12_offset = offset; offset += 4;
CC_master0_select2_1_r10_offset = offset; offset += 4;
CC_master0_select2_2_r11_offset = offset; offset += 4;
CC_master0_select2_2_r12_offset = offset; offset += 4;
CC_master0_select2_2_r13_offset = offset; offset += 4;
CC_master0_select2_2_r14_offset = offset; offset += 4;
CC_master0_select2_2_r17_offset = offset; offset += 4;
CC_master0_select3_0_r15_offset = offset; offset += 4;
CC_master0_select3_0_r16_offset = offset; offset += 4;
CC_master0_select3_1_r15_offset = offset; offset += 4;
CC_master0_select3_1_r16_offset = offset; offset += 4;
CC_dprc_r23_offset = offset; offset += 4;
CC_dprc_r26_offset = offset; offset += 4;
CC_dprc_r27_offset = offset; offset += 4;
CC_iowr_r20_offset = offset; offset += 4;
CC_iowr_r18_offset = offset; offset += 4;
CC_iowr_r19_offset = offset; offset += 4;
CC_iowr_r21_offset = offset; offset += 4;

CC_iowr_r19_H_offset = offset; offset += 4;

LL_dstm0_slave0_r19_M_last_offset = offset; offset += 4;
LL_ares_burst_r13_M_last_offset = offset; offset += 4;
CC_master0_select0_row2_r8_M_last_o_cnt_offset = offset; offset += 4;
CC_iowr_r19_L_M_last_offset = offset; offset += 4;

LR_dstm0_slave0_r18_L_last_offset = offset; offset += 4;
LR_ares_burst_r12_L_last_offset = offset; offset += 4;
CC_master0_select0_row1_r9_L_last_m_cnt_offset = offset; offset += 4;
CC_iowr_r18_L_last_offset = offset; offset += 4;
CC_iowr_r19_H_last_iowr_last_vld_bp_offset = offset; offset += 4;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%
%fid
%sfid2= fopen('test.s','w');
fid2= fopen(filename,'w');
fprintf(fid2,'%s:\n', funcname);

% !!!loop 
fprintf(fid2, '//------------- big_matrix ------------\n' )
fprintf(fid2, 'mov r2, #0 //loop_num_0\n');
fprintf(fid2, '__loop_load_left_matrix_start:\n');
fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2,'rst  sel=reset,hub,pecore,regtab1,regtab2,regtab3\n');

fprintf(fid2,'//================\n');
fprintf(fid2,'//load left matrix\n'); 
fprintf(fid2,'//================\n');
fprintf(fid2,'//-------------- connect -----------------\n');

fprintf(fid2,'// #m0_in_flash\n');
fprintf(fid2,'ldro r7,r0,#%d\n',m0_in_flash_offset);
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'mnts sel=slv,din=bs\n');
fprintf(fid2,'b #4\n');
fprintf(fid2,'mnts sel=iord,ch0=m1\n');
fprintf(fid2,'mnts sel=mas1,p0=iord0\n');
fprintf(fid2,'mnts sel=slv,din=m1\n');

fprintf(fid2,'mnts sel=mem,wr=on\n');

fprintf(fid2,'//--------------slave config ----------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid2,'ldro r18,r0,#%d\n',LL_dstm0_slave0_r18_offset);

fprintf(fid2,'//--------------M_last/L_last ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num_0\n', loop_num_0_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r19, r0, #%d\n',LL_dstm0_slave0_r19_M_last_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');

fprintf(fid2,'ldro r19,r0,#%d\n',LL_dstm0_slave0_r19_offset);
%fprintf(fid2,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
fprintf(fid2,'setrh r20,#2048   //grp_oft_addr1[15: 0]\n');

%<----------------------------------------------------------------------%


% (m0_in_flash<<8)|(m0_bit4_en<<4)|(log2(i_precision)<<0)

fprintf(fid2,'ldro r7,r0,#%d\n',m0_in_flash_offset);
fprintf(fid2,'lsl r7,#4\n');

fprintf(fid2,'ldro r6,r0,#%d\n',m0_bit4_en_offset);
fprintf(fid2,'add r7,r6\n');
fprintf(fid2,'lsl r7,#4\n');

fprintf(fid2,'ldro r6,r0,#%d\n',i_precision_offset);
fprintf(fid2,'lsr r6,#16\n');
fprintf(fid2,'add r7,r6\n');

fprintf(fid2,'cmp r7,#0x113\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(8/8),log2(8/8));
fprintf(fid2,'b #44\n');
fprintf(fid2,'cmp r7,#0x114\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(16/8),log2(16/8));
fprintf(fid2,'b #40\n');
fprintf(fid2,'cmp r7,#0x115\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(32/8),log2(32/8));
fprintf(fid2,'b #36\n');

fprintf(fid2,'cmp r7,#0x103\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(8/8),log2(8/8));
fprintf(fid2,'b #32\n');
fprintf(fid2,'cmp r7,#0x104\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(16/8),log2(16/8));
fprintf(fid2,'b #28\n');
fprintf(fid2,'cmp r7,#0x105\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(32/8),log2(32/8));
fprintf(fid2,'b #24\n');

fprintf(fid2,'cmp r7,#0x013\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=512bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(8/8),log2(8/8));
fprintf(fid2,'b #20\n');
fprintf(fid2,'cmp r7,#0x014\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=512bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(16/8),log2(16/8));
fprintf(fid2,'b #16\n');
fprintf(fid2,'cmp r7,#0x015\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=512bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(32/8),log2(32/8));
fprintf(fid2,'b #12\n');

fprintf(fid2,'cmp r7,#0x003\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(8/8),log2(8/8));
fprintf(fid2,'b #8\n');
fprintf(fid2,'cmp r7,#0x004\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(16/8),log2(16/8));
fprintf(fid2,'b #4\n');
fprintf(fid2,'cmp r7,#0x005\n');
fprintf(fid2,'bne #2\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n'); fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(32/8),log2(32/8));
%fprintf(fid2,'b #0\n');

%---------------------------------------------------------------------->%

fprintf(fid2,'//-------------- busrd/master config ---------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid2,'ldro r8,r0,#%d\n',LL_ares_burst_r8_offset);

% !!!loop 
% i_addr_m0 + loop_num_0*i_addr_m0_inc
fprintf(fid2, '//------------- big_matrix ------------\n' )
fprintf(fid2,'ldro r8,r0,#%d\n',i_addr_m0_offset);
fprintf(fid2,'andm r8,#0x7fff\n');
fprintf(fid2, 'ldro r7, r0, #%d //i_addr_m0_inc\n', i_addr_m0_inc_offset);
fprintf(fid2, 'mul r7, r2\n');
fprintf(fid2, 'add r8, r7 //i_addr_m0 + loop_num_0*i_addr_m0_inc\n');
fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2,'ldro r9,r0,#%d\n',LL_ares_burst_r9_offset);

fprintf(fid2,'//--------------M_last/L_last ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num_0\n', loop_num_0_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r13, r0, #%d\n',LL_ares_burst_r13_M_last_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r13,r0,#%d\n',LL_ares_burst_r13_offset);

%<----------------------------------------------------------------------%
fprintf(fid2,'// #m0_in_flash\n');
fprintf(fid2,'ldro r7,r0,#%d\n',m0_in_flash_offset);
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #11\n');

fprintf(fid2,'// #1\n');
fprintf(fid2,'ldro r12,r0,#%d\n',LL_ares_burst_r12_offset);
  fprintf(fid2,'// #m0_bit4_en\n');
  fprintf(fid2,'ldro r7,r0,#%d\n',m0_bit4_en_offset);
  fprintf(fid2,'cmp r7,#1\n');
  fprintf(fid2,'bne #3\n');
  fprintf(fid2,'ares mode=busrd,cfg=0,extend=%d,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n',1);
  fprintf(fid2,'b #2\n');
  fprintf(fid2,'ares mode=busrd,cfg=0,extend=%d,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n',0);
fprintf(fid2,'init start-busrd,start-slave0\n');
fprintf(fid2,'wait busrd,slave0\n');
fprintf(fid2,'b #11\n');

fprintf(fid2,'// #0\n');
fprintf(fid2,'setrl r14, #1\n');
fprintf(fid2,'ldro r12,r0,#%d\n',LL_ares_burst_r12_offset);
  fprintf(fid2,'// #m0_bit4_en\n');
  fprintf(fid2,'ldro r7,r0,#%d\n',m0_bit4_en_offset);
  fprintf(fid2,'cmp r7,#1\n');
  fprintf(fid2,'bne #3\n');
  fprintf(fid2,'ares mode=master1,io=0,idle=%d,extend=%d,step=32\n',1,1);
  fprintf(fid2,'b #2\n');
  fprintf(fid2,'ares mode=master1,io=0,idle=%d,extend=%d,step=32\n',0,0);
fprintf(fid2,'init start-master1,start-slave0\n');
fprintf(fid2,'wait master1,slave0\n');
%---------------------------------------------------------------------->%

% !!!loop 
fprintf(fid2, '//------------- big_matrix ------------\n' )
fprintf(fid2, 'mov r3, #0 //loop_num_1\n');
fprintf(fid2, '__loop_load_right_matrix_start:\n');
fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2,'rst  sel=reset,hub,regtab1,regtab2,regtab3\n');

fprintf(fid2,'//=================\n');
fprintf(fid2,'//load right matrix\n');
fprintf(fid2,'//=================\n');
fprintf(fid2,'//-------------- connect -----------------\n');

fprintf(fid2,'// #m1_in_flash\n');
fprintf(fid2,"ldro r7,r0,#%d\n",m1_in_flash_offset);
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'mnts sel=slv,din=bs\n');
fprintf(fid2,'b #4\n');
fprintf(fid2,'mnts sel=iord,ch0=m1\n');
fprintf(fid2,'mnts sel=mas1,p0=iord0\n');
fprintf(fid2,'mnts sel=slv,din=m1\n');

fprintf(fid2,'mnts sel=mem,wr=on\n');

fprintf(fid2,'//--------------slave config ----------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');

fprintf(fid2,'//--------------M_last/L_last ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num_1\n', loop_num_1_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r3, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r18, r0, #%d\n',LR_dstm0_slave0_r18_L_last_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r18,r0,#%d\n',LR_dstm0_slave0_r18_offset);
fprintf(fid2,'ldro r19,r0,#%d\n',LR_dstm0_slave0_r19_offset);

fprintf(fid2,'setrl r20,#4096   //grp_oft_addr0[15: 0]\n');%
fprintf(fid2,'setrh r20,#5120   //grp_oft_addr1[15: 0]\n');%
fprintf(fid2,'setrl r21,#6144   //grp_oft_addr2[15: 0]\n');%
fprintf(fid2,'setrh r21,#7168   //grp_oft_addr3[15: 0]\n');%


%<----------------------------------------------------------------------%
% (m1_in_flash<<8)|(m1bit4_en<<4)|(log2(i_precision)<<0)

fprintf(fid2,'ldro r7,r0,#%d\n',m1_in_flash_offset);
fprintf(fid2,'lsl r7,#4\n');

fprintf(fid2,'ldro r6,r0,#%d\n',m1_bit4_en_offset);
fprintf(fid2,'add r7,r6\n');
fprintf(fid2,'lsl r7,#4\n');

fprintf(fid2,'ldro r6,r0,#%d\n',i_precision_offset);
fprintf(fid2,'lsr r6,#16\n');
fprintf(fid2,'add r7,r6\n');

fprintf(fid2,'cmp r7,#0x113\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(8/8),log2(8/8));
fprintf(fid2,'b #44\n');
fprintf(fid2,'cmp r7,#0x114\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(16/8),log2(16/8));
fprintf(fid2,'b #40\n');
fprintf(fid2,'cmp r7,#0x115\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(32/8),log2(32/8));
fprintf(fid2,'b #36\n');

fprintf(fid2,'cmp r7,#0x103\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(8/8),log2(8/8));
fprintf(fid2,'b #32\n');
fprintf(fid2,'cmp r7,#0x104\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(16/8),log2(16/8));
fprintf(fid2,'b #28\n');
fprintf(fid2,'cmp r7,#0x105\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=128bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(32/8),log2(32/8));
fprintf(fid2,'b #24\n');

fprintf(fid2,'cmp r7,#0x013\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=512bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(8/8),log2(8/8));
fprintf(fid2,'b #20\n');
fprintf(fid2,'cmp r7,#0x014\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=512bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(16/8),log2(16/8));
fprintf(fid2,'b #16\n');
fprintf(fid2,'cmp r7,#0x015\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=512bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(32/8),log2(32/8));
fprintf(fid2,'b #12\n');

fprintf(fid2,'cmp r7,#0x003\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=256bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(8/8),log2(8/8));
fprintf(fid2,'b #8\n');
fprintf(fid2,'cmp r7,#0x004\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=256bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(16/8),log2(16/8));
fprintf(fid2,'b #4\n');
fprintf(fid2,'cmp r7,#0x005\n');
fprintf(fid2,'bne #2\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n'); fprintf(fid2,'dstm0 slave0,inband=256bit,outband=512bit\n'); fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(32/8),log2(32/8));
%fprintf(fid2,'b #0\n');
%---------------------------------------------------------------------->%


fprintf(fid2,'//-------------- busrd/master config ---------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');

%fprintf(fid2,'ldro r8,r0,#%d\n',LR_ares_burst_r8_offset);



% !!!loop 
% i_addr_m1 + loop_num_1*i_addr_m1_inc
fprintf(fid2, '//------------- big_matrix ------------\n' )
fprintf(fid2,'ldro r8,r0,#%d\n',i_addr_m1_offset);
fprintf(fid2, 'ldro r7, r0, #%d //i_addr_m1_inc\n',i_addr_m1_inc_offset);
fprintf(fid2, 'mul r7, r3\n');
fprintf(fid2, 'add r8, r7 //i_addr_m1 + loop_num_1*i_addr_m1_inc\n');
fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2,'ldro r9,r0,#%d\n',LR_ares_burst_r9_offset);
fprintf(fid2,'ldro r13,r0,#%d\n',LR_ares_burst_r13_offset);

%<----------------------------------------------------------------------%
fprintf(fid2,'// #m1_in_flash\n');
fprintf(fid2,'ldro r7,r0,#%d\n',m1_in_flash_offset);
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #17\n');

fprintf(fid2,'// #1\n');
fprintf(fid2,'//--------------M_last/L_last ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num_1\n', loop_num_1_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r3, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r12, r0, #%d\n',LR_ares_burst_r12_L_last_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r12,r0,#%d\n',LR_ares_burst_r12_offset);
  fprintf(fid2,'// #m1_bit4_en\n');
  fprintf(fid2,'ldro r7,r0,#%d\n',m1_bit4_en_offset);
  fprintf(fid2,'cmp r7,#1\n');
  fprintf(fid2,'bne #3\n');
  fprintf(fid2,'ares mode=busrd,cfg=0,extend=%d,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n',1);
  fprintf(fid2,'b #2\n');
  fprintf(fid2,'ares mode=busrd,cfg=0,extend=%d,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n',0);
fprintf(fid2,'init start-busrd,start-slave0\n');
fprintf(fid2,'wait busrd,slave0\n');
fprintf(fid2,'b #17\n');

fprintf(fid2,'// #0\n');
fprintf(fid2,'setrl r14, #1\n');
fprintf(fid2,'//--------------M_last/L_last ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num_1\n', loop_num_1_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r3, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r12, r0, #%d\n',LR_ares_burst_r12_L_last_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r12,r0,#%d\n',LR_ares_burst_r12_offset);
  fprintf(fid2,'// #m1_bit4_en\n');
  fprintf(fid2,'ldro r7,r0,#%d\n',m1_bit4_en_offset);
  fprintf(fid2,'cmp r7,#1\n');
  fprintf(fid2,'bne #3\n');
  fprintf(fid2,'ares mode=master1,io=0,idle=%d,extend=%d,step=32\n',1,1);
  fprintf(fid2,'b #2\n');
  fprintf(fid2,'ares mode=master1,io=0,idle=%d,extend=%d,step=32\n',0,0);
fprintf(fid2,'init start-master1,start-slave0\n');
fprintf(fid2,'wait master1,slave0\n');
%---------------------------------------------------------------------->%

fprintf(fid2,'rst  sel=reset,hub,regtab1,regtab2,regtab3\n');

fprintf(fid2,'//==========\n');
fprintf(fid2,'//caculation\n');
fprintf(fid2,'//==========\n');
fprintf(fid2,'//------------------ connect --------------------\n');

%<----------------------------------------------------------------------%
fprintf(fid2,'// #bias_en\n');
fprintf(fid2,'ldro r7,r0,#%d\n',bias_en_offset);
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #10\n');

fprintf(fid2,'// #bias_in_flash\n');
fprintf(fid2,'ldro r7,r0,#%d\n',bias_in_flash_offset);
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #4\n');
fprintf(fid2,'mnts sel=mas0,p0=mem,p1=mem,p2=bs\n');
fprintf(fid2,'mnts sel=bs,rd=on\n');
fprintf(fid2,'b #3\n');
fprintf(fid2,'mnts sel=iord,ch0=m0p2\n');
fprintf(fid2,'mnts sel=mas0,p0=mem,p1=mem,p2=iord0\n');

fprintf(fid2,'b #2\n');
fprintf(fid2,'mnts sel=mas0,p0=mem,p1=mem\n');
%---------------------------------------------------------------------->% 

fprintf(fid2,'mnts sel=mem,rd0=on,rd1=on\n');
fprintf(fid2,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid2,'mnts sel=iowr,din=pe\n');

%<----------------------------------------------------------------------%
fprintf(fid2,'// #bias_en\n');
fprintf(fid2,'ldro r7,r0,#%d\n',bias_en_offset);
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #2\n');
fprintf(fid2,'ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=1,reset=1,mode=0,en=1\n');
%---------------------------------------------------------------------->%

fprintf(fid2,'//-------------- master config ---------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid2,'ldro r8,r0,#%d\n',CC_master0_select0_row0_r8_offset);
fprintf(fid2,'ldro r9,r0,#%d\n',CC_master0_select0_row0_r9_offset);
fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[01000100],ces[00]\n');
fprintf(fid2,'ldro r8,r0,#%d\n',CC_master0_select0_row1_r8_offset);
fprintf(fid2,'//--------------M_last/L_last ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num_1\n', loop_num_1_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r3, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r9, r0, #%d\n',CC_master0_select0_row1_r9_L_last_m_cnt_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r9,r0,#%d\n',CC_master0_select0_row1_r9_offset);
fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row1,cmc[01000100],ces[00]\n');
fprintf(fid2,'//--------------M_last/L_last ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num_0\n', loop_num_0_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r8, r0, #%d\n',CC_master0_select0_row2_r8_M_last_o_cnt_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r8,r0,#%d\n',CC_master0_select0_row2_r8_offset);
fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row2,cmc[00000000],ces[00]\n');

%TODO:
%<---------------------------------------------------------------------%
fprintf(fid2,'// #bias_en\n');
fprintf(fid2,'ldro r7,r0,#%d\n',bias_en_offset);
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line0,elf[0000],efcs[10101010]\n'); 
fprintf(fid2,'b #2\n');
fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line0,elf[0000],efcs[10101010]\n');
%----------------------------------------------------------------------->%

fprintf(fid2,'setrl r10,#1    //SADDR+TADDR\n');  

fprintf(fid2,'ldro r12,r0,#%d\n',CC_master0_select2_0_r12_offset);

fprintf(fid2,'setrl r19,#%d   //P0-DATLENGTH\n',2);      %256bit
fprintf(fid2,'setrh r20,#%d   //P01-BASEADDR\n',2048);   
fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over8,eac[0000],cas[01010101]\n');   

fprintf(fid2,'ldro r10,r0,#%d\n',CC_master0_select2_1_r10_offset);
fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_high8,sel_master_over8,eac[0000],cas[00000001]\n');

fprintf(fid2,'setrl r10,#%d   //RADDR+WADDR\n',0);
%fprintf(fid2,'setrh r10,#%d   //RADDR+WADDR\n',0);

fprintf(fid2,'ldro r11,r0,#%d\n',CC_master0_select2_2_r11_offset);

%fprintf(fid2,'setrh r11,#%d   //RADDR+WADDR\n',0);

fprintf(fid2,'ldro r12,r0,#%d\n',CC_master0_select2_2_r12_offset);
fprintf(fid2,'ldro r13,r0,#%d\n',CC_master0_select2_2_r13_offset);

%fprintf(fid2,'setrh r13,#%d   //RADDR+WADDR\n',0);  
fprintf(fid2,'setrl r19,#%d   //P1-DATLENGTH\n',3);      %512bit
fprintf(fid2,'setrl r20,#%d   //P10-BASEADDR\n',4096);
fprintf(fid2,'setrh r20,#%d   //P11-BASEADDR\n',5120);   
fprintf(fid2,'setrl r21,#%d   //P12-BASEADDR\n',6144);
fprintf(fid2,'setrh r21,#%d   //P13-BASEADDR\n',7168);

%fprintf(fid2,'ldro r14,r0,#%d\n',CC_master0_select2_2_r14_offset);

% !!!loop 
% i_addr_bias + loop_num_0*i_addr_bias_inc
fprintf(fid2, '//------------- big_matrix ------------\n' )
fprintf(fid2,'ldro r7,r0,#%d\n',bias_en_offset);
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #8\n');
fprintf(fid2, 'ldro r14, r0, #%d //i_addr_bias\n', i_addr_bias_offset);
fprintf(fid2, 'ldro r7, r0, #%d //i_addr_bias_inc\n', i_addr_bias_inc_offset);
fprintf(fid2, 'mul r7, r2\n');
fprintf(fid2, 'add r14, r7 //i_addr_bias + loop_num_0*i_addr_bias_inc\n');  

fprintf(fid2, 'mov r4,r14\n');

fprintf(fid2, 'ldro r7, r0, #%d //i_addr_bias_inc2\n', i_addr_bias_inc2_offset);
fprintf(fid2, 'mul r7, r3\n');
fprintf(fid2, 'add r14, r7 //i_addr_bias + loop_num_1*i_addr_bias_inc2\n');

fprintf(fid2, 'mov r5,r14\n');

fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2,'ldro r17,r0,#%d\n',CC_master0_select2_2_r17_offset);

fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[01010101]\n');
fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_high8,sel_master_over0,eac[0000],cas[00000001]\n');

fprintf(fid2,'ldro r15,r0,#%d\n',CC_master0_select3_0_r15_offset);  %TODO
fprintf(fid2,'ldro r16,r0,#%d\n',CC_master0_select3_0_r16_offset);
fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0,dcl0\n');
fprintf(fid2,'ares mode=master0,sel=select3,rcils[0001],sel_counter_line1,sel_data_sour4,sel_dp0,dcl0\n');

fprintf(fid2,'ldro r15,r0,#%d\n',CC_master0_select3_1_r15_offset);
fprintf(fid2,'ldro r16,r0,#%d\n',CC_master0_select3_1_r16_offset);
fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp1,dcl0\n');
fprintf(fid2,'ares mode=master0,sel=select3,rcils[0100],sel_counter_line1,sel_data_sour4,sel_dp1,dcl0\n');

fprintf(fid2,'//---------------- pe config -----------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid2,'ldro r23,r0,#%d\n',CC_dprc_r23_offset);
fprintf(fid2,'setrl r24, #0x00FF     // MMAC0\n');
fprintf(fid2,'setrh r24, #0x00FF     // MMAC1\n');
fprintf(fid2,'setrl r25, #0x00FF     // MMAC2\n');
fprintf(fid2,'setrh r25, #0x00FF     // MMAC3\n');
fprintf(fid2,'ldro r26,r0,#%d\n',CC_dprc_r26_offset);
fprintf(fid2,'ldro r27,r0,#%d\n',CC_dprc_r27_offset);

%<----------------------------------------------------------------------%
fprintf(fid2,'ldro r7,r0,#%d\n', o_precision_offset);
fprintf(fid2,'and r7,#0xff\n');
fprintf(fid2,'cmp r7,#8\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dprc  intgnet=1,comshift=0,outlayer=0,intgnet-mode=1,outlayer-mode=%d\n',6-log2(8));
fprintf(fid2,'b #6\n');
fprintf(fid2,'cmp r7,#16\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'dprc  intgnet=1,comshift=0,outlayer=0,intgnet-mode=1,outlayer-mode=%d\n',6-log2(16));
fprintf(fid2,'b #2\n');
fprintf(fid2,'dprc  intgnet=1,comshift=0,outlayer=0,intgnet-mode=1,outlayer-mode=%d\n',6-log2(32));
%---------------------------------------------------------------------->%

fprintf(fid2,'//---------------- iow config -----------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');

%fprintf(fid2,'ldro r20,r0,#%d\n',CC_iowr_r20_offset);

% !!!loop 
% o_addr + loop_num_0*o_addr_inc_0 + loop_num_1*o_addr_inc_1
fprintf(fid2, '//------------- big_matrix ------------\n' )
fprintf(fid2,'ldro r20,r0,#%d\n',o_addr_offset);
fprintf(fid2, 'ldro r7, r0, #%d //o_addr_inc_0\n', o_addr_inc_0_offset);
fprintf(fid2, 'mul r7, r2\n');
fprintf(fid2, 'add r20, r7 //o_addr + loop_num_0*o_addr_inc_0\n');
fprintf(fid2, 'ldro r7, r0, #%d //o_addr_inc_0\n', o_addr_inc_1_offset);
fprintf(fid2, 'mul r7, r3\n');
fprintf(fid2, 'add r20, r7 //o_addr + loop_num_1*o_addr_inc_1\n');
fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2,'//--------------M_last/L_last ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num_1\n', loop_num_1_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r3, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r18, r0, #%d\n',CC_iowr_r18_L_last_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r18,r0,#%d\n',CC_iowr_r18_offset);

fprintf(fid2,'//--------------M_last/L_last ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num_0\n', loop_num_0_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r7, r0, #%d\n',CC_iowr_r19_L_M_last_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r7,r0,#%d\n',CC_iowr_r19_offset);
fprintf(fid2,'movl r19,r7\n');

fprintf(fid2,'//--------------M_last/L_last ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num_1\n', loop_num_1_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r3, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r7, r0, #%d\n',CC_iowr_r19_H_last_iowr_last_vld_bp_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r7,r0,#%d\n',CC_iowr_r19_H_offset);
fprintf(fid2,'movh r19,r7\n');
fprintf(fid2,'ldro r21,r0,#%d\n',CC_iowr_r21_offset);

%<----------------------------------------------------------------------%
fprintf(fid2,'ldro r7,r0,#%d\n', o_precision_offset);
fprintf(fid2,'and r7,#0xff\n');
fprintf(fid2,'cmp r7,#8\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'iowr bw=32bit,ch3=1,ch2=1,ch1=1,ch0=1\n'); 
fprintf(fid2,'b #6\n');
fprintf(fid2,'cmp r7,#16\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'iowr bw=64bit,ch3=1,ch2=1,ch1=1,ch0=1\n');
fprintf(fid2,'b #2\n');
fprintf(fid2,'iowr bw=128bit,ch3=1,ch2=1,ch1=1,ch0=1\n');
%---------------------------------------------------------------------->%

fprintf(fid2,'//--------------------------------------------\n');

%<----------------------------------------------------------------------%
fprintf(fid2,'ldro r7,r0,#%d\n', bias_en_offset);
fprintf(fid2,'ldro r6,r0,#%d\n', bias_in_flash_offset);
fprintf(fid2,'and r7,r6\n');
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #4\n');
fprintf(fid2,'init start-master0,start-busrd,start-pe,start-iowr\n');
fprintf(fid2,'wait master0,busrd,pe,iowr\n');
fprintf(fid2,'b #3\n');
fprintf(fid2,'init start-master0,start-pe,start-iowr\n');
fprintf(fid2,'wait master0,pe,iowr\n');
%---------------------------------------------------------------------->%

%fprintf(fid2,'wait interrupt\n');

% !!!loop 

fprintf(fid2, '//------------- big_matrix ------------\n' )
fprintf(fid2, 'ldro r7, r0, #%d //loop_num_1\n', loop_num_1_offset);
fprintf(fid2, 'add r3, #1\n');
fprintf(fid2, 'cmp r3, r7\n');
fprintf(fid2, 'blt __loop_load_right_matrix_start\n');
fprintf(fid2, '__loop_load_right_matrix_exit:\n');
fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2, 'ldro r7, r0, #%d //loop_num_0\n', loop_num_0_offset);
fprintf(fid2, 'add r2, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'blt __loop_load_left_matrix_start\n');
fprintf(fid2, '__loop_load_left_matrix_exit:\n');
fprintf(fid2, '//--------------------------------------------\n' )


fprintf(fid2,'ldro r7,r0,#%d\n',i_addr_m0_offset);
fprintf(fid2,'lsr r7,#31\n');
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'mov r0,#0\n');
fprintf(fid2,'wait interrupt\n');
fprintf(fid2,'mov r0,#0\n');
fprintf(fid2,'b lr\n');

fclose(fid2);


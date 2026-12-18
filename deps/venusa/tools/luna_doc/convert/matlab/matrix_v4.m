%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_addr_m0   = 0x0;
i_addr_m1   = 96*1024*1;

i_bias_addr	= 0x0;

o_addr      = 96*1024*2;

M           = 49;
N           = 34;
L           = 4;

bias_en     = 1;
bias_dtype  = '16bit'; % 16/32bit
bias_format = 'col-align'; % row-align
%bias_format = 'row-align';
%bias_shift = 0; % acc + bias for row format 
%bias_shift = 0; % acc + bias for col format
%bias_shift = 1; % acc + (bias<<16) for col format
bias_shift  = 0 ; % 0 16 32 48 %   

m0_bit4_en  = 0;
m1_bit4_en  = 0;

i_precision = 16;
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

bias_format2master = 0
bias_dtype2master = 0
bias_dtype2pe = 0
switch [bias_dtype bias_format]
    case ['32bit','row-align'] 
        bias_dtype2master = 0;
        bias_format2master= 0;
        bias_dtype2pe     = 0;
    case ['16bit','row-align']
        bias_dtype2master = 1;
        bias_format2master= 0;
        bias_dtype2pe     = 1;
    case ['16bit','col-align']
        bias_dtype2master = 0;
        bias_format2master= 1;
        bias_dtype2pe     = 1;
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
      if(o_precision ~= 64)
        l_cnt = 4;                         %cnt5 for every point output hold
      else
        l_cnt = 9;                         %cnt5 for every point output hold
      end
      m_cnt = ceil(L/8);                 %cnt6 for right matrix col cnt
      if(h_cnt>=9)
        n_cnt = 0;                 %cnt7 for every line output hold
      else
        n_cnt = 9-h_cnt;           %cnt7 for every line output hold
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
      if(o_precision ~= 64)      
        l_cnt = 1;                         %cnt5 for every point output hold
      else
        l_cnt = 9;                         %cnt5 for every point output hold
      end
      m_cnt = ceil(L/8);                 %cnt6 for right matrix col cnt
      if(h_cnt>=6)
        n_cnt = 0;                 %cnt7 for every line output hold
      else
        n_cnt = 6-h_cnt;           %cnt7 for every line output hold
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
l_mod = mod(L, 8)
if(l_mod~=0 && l_mod<=4)
  iowr_last_vld_bp = 1;
else
  iowr_last_vld_bp = 0;
end

switch(o_precision)
   case 8
       iowr_chan_flush = 0;
   case 16
       iowr_chan_flush = 0;
   case 32
       iowr_chan_flush = 0;
   case 64
       iowr_chan_flush = 1;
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



%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%
fid2= fopen('test.s','w');
fprintf(fid2,'//================\n');
fprintf(fid2,'//load left matrix\n'); 
fprintf(fid2,'//================\n');
fprintf(fid2,'rst sel=reset,hub\n');
fprintf(fid2,'//-------------- connect -----------------\n');
if(m0_in_flash==1)
  fprintf(fid2,'mnts sel=slv,din=bs\n');
else
  fprintf(fid2,'mnts sel=iord,ch0=m1\n');
  fprintf(fid2,'mnts sel=mas1,p0=iord0\n');
  fprintf(fid2,'mnts sel=slv,din=m1\n');
end
fprintf(fid2,'mnts sel=mem,wr=on\n');

fprintf(fid2,'//--------------slave config ----------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',N);
fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid2,'setrl r19,#%d     //C[15: 0]\n',M);
%fprintf(fid2,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
fprintf(fid2,'setrh r20,#2048   //grp_oft_addr1[15: 0]\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=1\n');
if(m0_in_flash==1)
  fprintf(fid2,'dstm0 slave0,inband=128bit,outband=256bit\n');
else 
  if(m0_bit4_en)
    fprintf(fid2,'dstm0 slave0,inband=512bit,outband=256bit\n');
  else
    fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
  end
end
fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(i_precision/8),log2(i_precision/8));

fprintf(fid2,'//-------------- busrd/master config ---------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid2,'setr  r8,  #%d\n',i_addr_m0);
fprintf(fid2,'setr  r9,  #%d\n',i_interval0);
fprintf(fid2,'setrl r13, #%d\n',M);
fprintf(fid2,'setrh r13, #1 \n');
if(m0_in_flash)
  if(m0_bit4_en)
    fprintf(fid2,'setr r12, #%d\n',ceil(N*i_precision/16));
  else
    fprintf(fid2,'setr r12, #%d\n',N*i_precision/8);
  end
  fprintf(fid2,'ares mode=busrd,cfg=1,ahb_param=%d\n',ahb_param);
  fprintf(fid2,'ares mode=busrd,cfg=0,extend=%d,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n',m0_bit4_en);
  fprintf(fid2,'init start-busrd,start-slave0\n');
  fprintf(fid2,'wait busrd,slave0\n');
else
  fprintf(fid2,'setrl r14, #1\n');
  if(m0_bit4_en)
    fprintf(fid2,'setrl r12, #%d\n',ceil(N*i_precision/512));
  else
    fprintf(fid2,'setrl r12, #%d\n',ceil(N*i_precision/256));
  end
  fprintf(fid2,'ares mode=master1,io=0,idle=%d,extend=%d,step=32\n',m0_bit4_en,m0_bit4_en);
  fprintf(fid2,'init start-master1,start-slave0\n');
  fprintf(fid2,'wait master1,slave0\n');
end

fprintf(fid2,'//=================\n');
fprintf(fid2,'//load right matrix\n');
fprintf(fid2,'//=================\n');
fprintf(fid2,'//-------------- connect -----------------\n');
if(m1_in_flash==1)
  fprintf(fid2,'mnts sel=slv,din=bs\n');
else
  fprintf(fid2,'mnts sel=iord,ch0=m1\n');
  fprintf(fid2,'mnts sel=mas1,p0=iord0\n');
  fprintf(fid2,'mnts sel=slv,din=m1\n');
end
fprintf(fid2,'mnts sel=mem,wr=on\n');

fprintf(fid2,'//--------------slave config ----------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',L);
fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid2,'setrl r19,#%d     //C[15: 0]\n',N);
fprintf(fid2,'setrl r20,#4096   //grp_oft_addr0[15: 0]\n');%
fprintf(fid2,'setrh r20,#5120   //grp_oft_addr1[15: 0]\n');%
fprintf(fid2,'setrl r21,#6144   //grp_oft_addr2[15: 0]\n');%
fprintf(fid2,'setrh r21,#7168   //grp_oft_addr3[15: 0]\n');%
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n');
if(m1_in_flash)
  fprintf(fid2,'dstm0 slave0,inband=128bit,outband=512bit\n');
else 
  if(m1_bit4_en)
    fprintf(fid2,'dstm0 slave0,inband=512bit,outband=512bit\n');
  else
    fprintf(fid2,'dstm0 slave0,inband=256bit,outband=512bit\n');
  end
end
fprintf(fid2,'dstm0 slave0,precision=%d,stride=%d\n',log2(i_precision/8),log2(i_precision/8));

fprintf(fid2,'//-------------- busrd/master config ---------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid2,'setr  r8,  #%d\n',i_addr_m1);
fprintf(fid2,'setr  r9,  #%d\n',i_interval1);
fprintf(fid2,'setrl r13, #%d\n',N);
fprintf(fid2,'setrh r13, #%d\n',1);
if(m1_in_flash)
  if(m1_bit4_en)
    fprintf(fid2,'setr  r12, #%d\n',ceil(L*i_precision/16));
  else
    fprintf(fid2,'setr  r12, #%d\n',mod(L*i_precision/8,2^16));
  end
  fprintf(fid2,'ares mode=busrd,cfg=1,ahb_param=%d\n',ahb_param);
  fprintf(fid2,'ares mode=busrd,cfg=0,extend=%d,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n',m1_bit4_en);
  fprintf(fid2,'init start-busrd,start-slave0\n');
  fprintf(fid2,'wait busrd,slave0\n');
else
  fprintf(fid2,'setrl r14, #%d\n',1);
  if(m1_bit4_en)
    fprintf(fid2,'setrl r12, #%d\n',ceil(L*i_precision/512));
  else
    fprintf(fid2,'setrl r12, #%d\n',ceil(L*i_precision/256));
  end
  fprintf(fid2,'ares mode=master1,io=0,idle=%d,extend=%d,step=32\n',m1_bit4_en,m1_bit4_en);
  fprintf(fid2,'init start-master1,start-slave0\n');
  fprintf(fid2,'wait master1,slave0\n');
end

fprintf(fid2,'//==========\n');
fprintf(fid2,'//caculation\n');
fprintf(fid2,'//==========\n');
fprintf(fid2,'//------------------ connect --------------------\n');
if(bias_en)
  if(bias_in_flash)
    fprintf(fid2,'mnts sel=mas0,p0=mem,p1=mem,p2=bs\n');
    fprintf(fid2,'mnts sel=bs,rd=on\n');
  else 
    fprintf(fid2,'mnts sel=iord,ch0=m0p2\n');
    fprintf(fid2,'mnts sel=mas0,p0=mem,p1=mem,p2=iord0\n');
  end
else 
fprintf(fid2,'mnts sel=mas0,p0=mem,p1=mem\n');
end 
fprintf(fid2,'mnts sel=mem,rd0=on,rd1=on\n');
fprintf(fid2,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid2,'mnts sel=iowr,din=pe\n');

if(bias_en)
  fprintf(fid2,'ares mode=busrd,cfg=1,ahb_param=%d\n',ahb_param);
  fprintf(fid2,'ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=1,reset=0,mode=0,en=1\n');
else
end

fprintf(fid2,'//-------------- master config ---------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid2,'setrl r8, #%d   //S+T\n',s_cnt);  %cnt-0
fprintf(fid2,'setrh r8, #%d   //S+T\n',t_cnt);  %cnt-1
fprintf(fid2,'setrl r9, #%d   //S+T\n',r_cnt);  %cnt-2
%fprintf(fid2,'setrh r9, #%d   //R+W\n',0);     %cnt-3
fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[01000100],ces[00]\n');
fprintf(fid2,'setrl r8, #%d   //S+T\n',h_cnt);  %cnt-4
fprintf(fid2,'setrh r8, #%d   //S+T\n',l_cnt);  %cnt-5
fprintf(fid2,'setrl r9, #%d   //S+T\n',m_cnt);  %cnt-6
fprintf(fid2,'setrh r9, #%d   //S+T\n',n_cnt);  %cnt-7
fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row1,cmc[01000100],ces[00]\n');
fprintf(fid2,'setrl r8, #%d   //S+T\n',o_cnt);  %cnt-8
fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row2,cmc[00000000],ces[00]\n');
if(bias_en)
  fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line0,elf[0000],efcs[10101010]\n'); 
else
  fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line0,elf[0000],efcs[10101010]\n');
end 
fprintf(fid2,'setrl r10,#1    //SADDR+TADDR\n');        
%fprintf(fid2,'setrh r10,#%d   //RADDR+WADDR\n',0);
%fprintf(fid2,'setrl r11,#%d   //HADDR+CADDR\n',0);
%fprintf(fid2,'setrh r11,#%d   //HADDR+CADDR\n',0);
fprintf(fid2,'setrl r12,#%d   //HADDR+CADDR\n',r_addr);  %for p0 cnt4 start addr
fprintf(fid2,'setrl r19,#%d   //P0-DATLENGTH\n',2);      %256bit
%fprintf(fid2,'setrl r20,#%d   //P00-BASEADDR\n',0);
fprintf(fid2,'setrh r20,#%d   //P01-BASEADDR\n',2048);   
%fprintf(fid2,'setrl r21,#%d   //P02-BASEADDR\n',0);
%fprintf(fid2,'setrh r21,#%d   //P03-BASEADDR\n',0);
fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over8,eac[0000],cas[01010101]\n');
fprintf(fid2,'setrl r10,#%d   //SADDR+TADDR\n',h_addr);  %for p0 cnt8 start addr       
fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_high8,sel_master_over8,eac[0000],cas[00000001]\n');
fprintf(fid2,'setrl r10,#%d   //RADDR+WADDR\n',0);
%fprintf(fid2,'setrh r10,#%d   //RADDR+WADDR\n',0);
fprintf(fid2,'setrl r11,#%d   //HADDR+CADDR\n',l_addr);  %for p1 cnt2 start addr  
%fprintf(fid2,'setrh r11,#%d   //RADDR+WADDR\n',0);
fprintf(fid2,'setrl r12,#%d   //HADDR+CADDR\n',m_addr);  %for p1 cnt4 start addr
fprintf(fid2,'setrl r13,#%d   //RADDR+WADDR\n',h_addr);  %for p1 cnt6 start addr
%fprintf(fid2,'setrh r13,#%d   //RADDR+WADDR\n',0);  
fprintf(fid2,'setrl r19,#%d   //P1-DATLENGTH\n',3);      %512bit
fprintf(fid2,'setrl r20,#%d   //P10-BASEADDR\n',4096);
fprintf(fid2,'setrh r20,#%d   //P11-BASEADDR\n',5120);   
fprintf(fid2,'setrl r21,#%d   //P12-BASEADDR\n',6144);
fprintf(fid2,'setrh r21,#%d   //P13-BASEADDR\n',7168);
%%%%%%%%%%%%%%%%%%%%  bias here
if(bias_en)
        fprintf(fid2,'setr  r14,#%d                \n',i_bias_addr);
        fprintf(fid2,'setrl r17,#%d                \n',bias_format2master*2^14+2^13+bias_dtype2master*2^12);
        if(strcmp(bias_format,'row-align'))
          fprintf(fid2,'setrh r17,#%d                \n',8*2^6 + 2^13 + 3*2);%bias cnt selc %2^13 for iord 128 % +3*2 for p0p1 read data from localmemory
        else 
            fprintf(fid2,'setrh r17,#%d                \n',6*2^6 + 2^13 + 3*2);
        end
else
        fprintf(fid2,'setrh r17,#%d                \n',3*2); % +3*2 for p0p1 read data from localmemory
end
fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[01010101]\n');
fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_high8,sel_master_over0,eac[0000],cas[00000001]\n');
%fprintf(fid2,'setrl r15,#%d                \n',0);
fprintf(fid2,'setrl r16,#%d            \n',p0_rota_l);% R rshift 32bit
fprintf(fid2,'setrh r16,#%d            \n',p0_rota_h);% R rshift 32bit
fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0,dcl0\n');
fprintf(fid2,'ares mode=master0,sel=select3,rcils[0001],sel_counter_line1,sel_data_sour4,sel_dp0,dcl0\n');
fprintf(fid2,'setrl r15,#%d                \n',dp_w*16+dp_h*4+dp_c);
fprintf(fid2,'setrl r16,#%d            \n',p1_rota_l);% S rshift 64bit
fprintf(fid2,'setrh r16,#%d            \n',p1_rota_h);% S rshift 64bit
fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp1,dcl0\n');
fprintf(fid2,'ares mode=master0,sel=select3,rcils[0100],sel_counter_line1,sel_data_sour4,sel_dp1,dcl0\n');

fprintf(fid2,'//---------------- pe config -----------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid2,'setrh r23, #0x%x030     // SHIFT_MODE  \n',bias_format2master*2^3+bias_dtype2pe*2^2+bias_shift*2^0);
fprintf(fid2,'setrl r23, #0x%x       // SHIFT_VALUE \n',shift);
fprintf(fid2,'setrl r24, #0x00FF     // MMAC0\n');
fprintf(fid2,'setrh r24, #0x00FF     // MMAC1\n');
fprintf(fid2,'setrl r25, #0x00FF     // MMAC2\n');
fprintf(fid2,'setrh r25, #0x00FF     // MMAC3\n');
fprintf(fid2,'setrl r26, #0x0%x%x%x  // SIGN_DET\n',bias_en*2,inband_w*4+phase_mode,12+sign_mode);    
fprintf(fid2,'setrh r26, #0x0%x%x4   // OUTPUT FORMAT\n',cnt_t,log2(o_precision)-3);
fprintf(fid2,'setrl r27, #%d         // INTEGR LENGTH\n',ceil(N/8)-1);
%fprintf(fid2,'setrh r27, #0          // INTEGR LENGTH\n');
fprintf(fid2,'dprc  intgnet=1,comshift=0,outlayer=0,intgnet-mode=1,outlayer-mode=%d\n',6-log2(o_precision));

fprintf(fid2,'//---------------- iow config -----------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid2,'setr  r20,#%d     //address       \n',o_addr);
fprintf(fid2,'setr  r18,#%d     //channel length\n',L*o_precision/8);
fprintf(fid2,'setrl r19,#%d     //channel number\n',M);
fprintf(fid2,'setrh r19,#%d     //chan_flush, bypass last vld\n', iowr_chan_flush*2^1 + iowr_last_vld_bp*2^0);
fprintf(fid2,'setr  r21,#%d     //interval      \n',o_interval);
switch(o_precision)
  case 8
    fprintf(fid2,'iowr bw=32bit,ch3=1,ch2=1,ch1=1,ch0=1\n');  %output 2cyclex4x4 matrix block
  case 16
    fprintf(fid2,'iowr bw=64bit,ch3=1,ch2=1,ch1=1,ch0=1\n');
  case 32
    fprintf(fid2,'iowr bw=128bit,ch3=1,ch2=1,ch1=1,ch0=1\n');
  case 64
    fprintf(fid2,'iowr bw=256bit,ch3=1,ch2=1,ch1=1,ch0=1\n');
end
fprintf(fid2,'//--------------------------------------------\n');
if(bias_en && bias_in_flash)
        fprintf(fid2,'init start-master0,start-busrd,start-pe,start-iowr\n');
        fprintf(fid2,'wait master0,busrd,pe,iowr\n');
else 
        fprintf(fid2,'init start-master0,start-pe,start-iowr\n');
        fprintf(fid2,'wait master0,pe,iowr\n');
end
fprintf(fid2,'wait interrupt\n');
fclose(fid2);

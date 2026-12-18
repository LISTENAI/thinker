%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
i_addr = 0;
o_addr = 2*96*1024;
i_precision = 32;
o_precision = 32;
cfg_w0_offset = 0;
W0 = 8296;
H0 = 2;
W1 = 8296;   %% > cfg_w + cfg_w1_offset
H1 = 2;
C  = 1;
cfg_w1_offset = 0;
cfg_w = 1713; %% cfg_w + cfg_w0_offset < W0
cfg_h0_offset = 0; %% cfg_h0_offset + cfg_h <= H0
cfg_h1_offset = 0;%% cfg_h_offset + cfg_h <= H1
cfg_h = 2; %%cfg_h <= H0
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
i_addr = i_addr + cfg_w0_offset*i_precision/8 + cfg_h0_offset*W0*i_precision/8;
i_interval0= W0*i_precision/8;   % i_interval0 <= 2^15
i_interval1= H0*i_interval0;
o_interval = W1*o_precision/8;
iow_bw=256*o_precision/i_precision;
o_addr = o_addr + cfg_w1_offset*o_precision/8+cfg_h1_offset*o_interval;

w_cnt = ceil(cfg_w*i_precision/256);
h_cnt = cfg_h;
c_cnt = C;
n_cnt = 1;

%%loop use
i_addr_inc = W0*H0*i_precision/8;
o_addr_inc = W1*H1*o_precision/8;


%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%
%{
if(cfg_h == H1)
  fid1= fopen('test.s','w');
  fprintf(fid1,'rst sel=reset,hub,regtab1,regtab2,regtab3\n');
  fprintf(fid1,'//-------------- connect -----------------\n');
  fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
  fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
  fprintf(fid1,'mnts sel=iowr,din=m0l\n');
  fprintf(fid1,'//-------------- master config ---------------\n');
  %fprintf(fid1,'setr r8, #%d\n',i_addr);
  %fprintf(fid1,'setr r9, #%d\n',i_interval0);
  %fprintf(fid1,'setr  r10, #%d\n',i_interval1);
  %fprintf(fid1,'setrl r13, #%d\n',H0);
  %fprintf(fid1,'setrh r13, #%d\n',C);
  %fprintf(fid1,'setrl r14, #1\n');
  %fprintf(fid1,'setrl r12, #%d\n',ceil(cfg_w*i_precision/256));
  %fprintf(fid1,'ares mode=master1,io=0,idle=1,step=32\n');
  fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
  fprintf(fid1,'setrl r8, #%d   //S+T\n',w_cnt);  %cnt-0
  fprintf(fid1,'setrh r8, #%d   //S+T\n',n_cnt);  %cnt-1
  fprintf(fid1,'setrl r9, #%d   //S+T\n',h_cnt);  %cnt-2
  %fprintf(fid1,'setrh r9, #%d   //R+W\n',0);     %cnt-3
  fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
  fprintf(fid1,'setrl r8, #%d   //S+T\n',c_cnt);  %cnt-4
  fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row1,cmc[00000000],ces[00]\n');
  fprintf(fid1,'ares mode=master0,sel=select1,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
  fprintf(fid1,'setr r20,#%d   //P00-BASEADDR\n',i_addr);
  fprintf(fid1,'setrl r10,#32    //SADDR+TADDR\n');    %cnt0 addr interval    
  fprintf(fid1,'setrl r11,#%d   //HADDR+CADDR\n',i_interval0);  %cnt2 addr interval
  fprintf(fid1,'setrl r12,#%d   //HADDR+CADDR\n',i_interval1);  %for cnt4 addr interval
  fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over4,eac[0000],cas[00010101]\n');
  fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
  fprintf(fid1,'//-------------- iowr config -----------------\n');
  fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
  fprintf(fid1,'setr r20, #%d\n',o_addr);
  fprintf(fid1,'setr r18,#%d     //channel length low  16bit\n',cfg_w*o_precision/8 );
  fprintf(fid1,'setrl r19,#%d     //channel number\n',cfg_h*C );
  fprintf(fid1,'setr  r21,#%d     //interval      \n',o_interval);
  fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
  fprintf(fid1,'//--------------------------------------------\n');
  fprintf(fid1,'init start-master0,start-iowr\n');
  fprintf(fid1,'wait master0,iowr\n');
  fprintf(fid1,'wait interrupt\n');
  fclose(fid1);
else
%}
  fid1= fopen('test.s','w');
  fprintf(fid1,'rst sel=reset,hub,regtab1,regtab2,regtab3\n');
  fprintf(fid1,'//-------------- config register---------------\n');
  fprintf(fid1,'setr r1,#%d\n',i_addr     );
  fprintf(fid1,'setr r2,#%d\n',i_addr_inc     );
  fprintf(fid1,'setr r3,#%d\n',o_addr  );
  fprintf(fid1,'setr r4,#%d\n',C  );
  fprintf(fid1,'setr r5,#%d\n',o_addr_inc     );

  fprintf(fid1,'__loop_load_nextc_data:\n');
  fprintf(fid1,'//-------------- connect -----------------\n');
  fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
  fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
  fprintf(fid1,'mnts sel=iowr,din=m0l\n');
  fprintf(fid1,'//-------------- master config ---------------\n');
  fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
  fprintf(fid1,'setrl r8, #%d   //S+T\n',w_cnt);  %cnt-0
  fprintf(fid1,'setrh r8, #%d   //S+T\n',n_cnt);  %cnt-1
  fprintf(fid1,'setrl r9, #%d   //S+T\n',h_cnt);  %cnt-2
  %fprintf(fid1,'setrh r9, #%d   //R+W\n',0);     %cnt-3
  fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
  fprintf(fid1,'ares mode=master0,sel=select1,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
  fprintf(fid1,'mov r20,r1\n');
  fprintf(fid1,'setrl r10,#32    //SADDR+TADDR\n');    %cnt0 addr interval    
  fprintf(fid1,'setrl r11,#%d   //HADDR+CADDR\n',i_interval0);  %cnt2 addr interval  % bit15 for sign
  fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
  fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
  fprintf(fid1,'//-------------- iowr config -----------------\n');
  fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
  fprintf(fid1,'mov r20,r3\n');
  fprintf(fid1,'setr r18,#%d     //channel length low  16bit\n',cfg_w*o_precision/8 );
  fprintf(fid1,'setrl r19,#%d     //channel number\n',cfg_h );
  fprintf(fid1,'setr  r21,#%d     //interval      \n',o_interval);
  fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
  fprintf(fid1,'//--------------------------------------------\n');
  fprintf(fid1,'init start-master0,start-iowr\n');
  fprintf(fid1,'wait master0,iowr\n');
  fprintf(fid1,'//--------------loop logic---------------\n');
  fprintf(fid1,'add r1,r2\n');                                                                  
  fprintf(fid1,'add r3,r5\n');   
  fprintf(fid1,'sub r4,#1\n');                                        
  fprintf(fid1,'cmp r4,#0\n');                                        
  fprintf(fid1,'beq __loop_end\n');                                    
  fprintf(fid1,'b __loop_load_nextc_data\n');                        
  fprintf(fid1,'__loop_end:\n');
  fprintf(fid1,'wait interrupt\n');
  fclose(fid1);
%end

%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%




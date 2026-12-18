function rgb_sub128_param(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
%i_addr         = 0;
%o_addr         = 50000;
%cfg_size       = 256;%unit:byte must <= 8*8*1024
ahb_en         = 0;

%case_name      = 'rgb';


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%in_num = ceil(cfg_size * 8 /64);    
 
offset                = 0;
i_addr_offset         = offset; offset += 4;
o_addr_offset         = offset; offset += 4;
cfg_size_offset       = offset; offset += 4;
ahb_en_offset         = offset; offset += 4;


%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%
%fid1= fopen('../../assembler/test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);

fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3,hub,pecore\n');
fprintf(fid1,'//=================================\n');
fprintf(fid1,'//====Initial Local Memory to 0====\n');
fprintf(fid1,'//=================================\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=mas0,p0=reg\n');
fprintf(fid1,'mnts sel=slv,din=m0l\n');
fprintf(fid1,'mnts sel=mem,wr=on\n');

fprintf(fid1,'//------------- master0 config -----------\n');
fprintf(fid1,'setrl r8, #2048   //S\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');

fprintf(fid1,'//--------------slave config ----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setrl r18,#32768  //W[15: 0]\n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
fprintf(fid1,'setrh r20,#2048   //grp_oft_addr1[15: 0]\n');
fprintf(fid1,'setrl r21,#4096   //grp_oft_addr2[15: 0]\n');
fprintf(fid1,'setrh r21,#6144   //grp_oft_addr3[15: 0]\n');
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=512bit,outband=512bit\n');

fprintf(fid1,'init start-master0,start-slave0\n');
fprintf(fid1,'wait master0,slave0\n');



fprintf(fid1,'//=================================\n');
fprintf(fid1,'//========== Load Data ============\n');
fprintf(fid1,'//=================================\n');
fprintf(fid1,'//-------------- connect -----------------\n');
if(ahb_en==1)
  fprintf(fid1,'mnts sel=slv,din=bs\n');
else
  fprintf(fid1,'mnts sel=iord,ch0=m1\n');
  fprintf(fid1,'mnts sel=mas1,p0=iord0\n');
  fprintf(fid1,'mnts sel=slv,din=m1\n');
end
fprintf(fid1,'mnts sel=mem,wr=on\n');

fprintf(fid1,'//--------------slave config ----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',ceil(cfg_size/4));
fprintf(fid1,'ldro r7,r0,#%d\n',cfg_size_offset);
fprintf(fid1,'add r7,#3\n');
fprintf(fid1,'lsr r7,#2\n');
fprintf(fid1,'movl r18,r7\n');

fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=0\n');
if(ahb_en==1)
  fprintf(fid1,'dstm0 slave0,inband=128bit,outband=128bit\n');
else 
  fprintf(fid1,'dstm0 slave0,inband=256bit,outband=128bit\n');
end
fprintf(fid1,'dstm0 slave0,precision=2,stride=0\n');

fprintf(fid1,'//-------------- busrd/master1 config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setr  r8,  #%d\n',i_addr);
fprintf(fid1,'ldro r8,r0,#%d\n',i_addr_offset);

fprintf(fid1,'setrl r13, #1 \n');
fprintf(fid1,'setrh r13, #1 \n');
if(ahb_en==1)
  %fprintf(fid1,'setr r12, #%d\n',cfg_size);
  fprintf(fid1,'ldro r12,r0,#%d\n',cfg_size_offset);
  fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n');
  fprintf(fid1,'init start-busrd,start-slave0\n');
  fprintf(fid1,'wait busrd,slave0\n');
else
  fprintf(fid1,'setrl r14, #1\n');
  %fprintf(fid1,'setrl r12, #%d\n',ceil(cfg_size*8/256));
  fprintf(fid1,'ldro r7,r0,#%d\n',cfg_size_offset);
  fprintf(fid1,'lsl r7,#3\n');
  fprintf(fid1,'add r7,#255\n');
  fprintf(fid1,'lsr r7,#8\n');
  fprintf(fid1,'movl r12,r7\n');
  fprintf(fid1,'ares mode=master1,io=0,idle=1,extend=0,step=32\n');
  fprintf(fid1,'init start-master1,start-slave0\n');
  fprintf(fid1,'wait master1,slave0\n');
end


fprintf(fid1,'//=================================\n');
fprintf(fid1,'//===========Calculate=============\n');
fprintf(fid1,'//=================================\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'setr r8 , #0x00800080\n');
fprintf(fid1,'setr r9 , #0x00800080\n');
fprintf(fid1,'setr r10, #0x00800080\n');
fprintf(fid1,'setr r11, #0x00800080\n');

fprintf(fid1,'mnts sel=mas0,p1=mem\n');
fprintf(fid1,'mnts sel=mem,rd1=on\n');
fprintf(fid1,'mnts sel=pe,row=m0h,col=1\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');

fprintf(fid1,'//-------------- master config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',in_num);   
%in_num = ceil(cfg_size * 8 /64);
fprintf(fid1,'ldro r7,r0,#%d\n',cfg_size_offset);
fprintf(fid1,'lsl r7,#3\n');
fprintf(fid1,'add r7,#63\n');
fprintf(fid1,'lsr r7,#6\n');
fprintf(fid1,'movl r8,r7\n');

fprintf(fid1,'setrl r10,#1    //SADDR\n');
%fprintf(fid1,'setr  r20,#%d   //P0-BASEADDR\n',i_addr);
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
fprintf(fid1,'setrh  r17,#%d   //iord_ind\n',2^13+2^2);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%fprintf(fid1,'setr r15,#%d    \n',in_mask*2^12);
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour7\n');
fprintf(fid1,'setrl r15,#%d    \n',1*2^4+1);
fprintf(fid1,'setrl r16,#%d    \n',2);
fprintf(fid1,'ares mode=master0,sel=select3,rcils[0001],sel_dp1,dcl2\n');

fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr r8,   #0xffffffff   \n');
fprintf(fid1,'setr r10,  #0x00010001   \n');
fprintf(fid1,'mov r9, r8               \n');
fprintf(fid1,'mov r11,r10              \n');
fprintf(fid1,'setrh r22, #0x2424 // SWICH_MUX \n');
fprintf(fid1,'setrh r23, #0x0010 // SHIFT_MODE \n');
fprintf(fid1,'setrl r24, #0x5542 // MMAC0\n');
fprintf(fid1,'setrh r24, #0x29C3 // MMAC1\n');
fprintf(fid1,'setrl r25, #0x5542 // MMAC2\n');
fprintf(fid1,'setrh r25, #0x29C3 // MMAC3\n');
fprintf(fid1,'setrl r26, #0x5421 // SIGN_DET\n');    
fprintf(fid1,'setrh r26, #0x0102 \n');
fprintf(fid1,'setrl r27, #0x1    // INTEGR LENGTH\n',1);
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=3,outlayer-mode=2\n');

fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setr  r20,#%d   //address \n',o_addr);
fprintf(fid1,'ldro r20,r0,#%d\n',o_addr_offset);
%fprintf(fid1,'setr  r18,#%d   //channel length low  16bit\n',cfg_size);
fprintf(fid1,'ldro r18,r0,#%d\n',cfg_size_offset);
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'iowr bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');


fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,master0\n');


%fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'ldro r7,r0,#%d\n',i_addr_offset);
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');

fclose(fid1);

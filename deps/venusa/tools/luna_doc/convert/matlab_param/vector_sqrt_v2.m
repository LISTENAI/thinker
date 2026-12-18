function vector_sqrt_v2(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_precision    = 32;
o_precision    = 32;
i_addr         = 0;
o_addr         = 32768+31;
cfg_shift_type = 0;
cfg_shift      = 15;
cfg_size       = 8192;%386594094

cfg_check_type = {'vector_sqrt','vector_sqrt_rcp'};
id=1;

case_name = cfg_check_type{id};

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
in_num = ceil(cfg_size * i_precision /256);
in_mask= mod (cfg_size * i_precision, 256)/8;
ou_num = cfg_size * o_precision/8;
 
iow_bw=256*o_precision/i_precision;

intval=0;
com_shift = cfg_shift+64*cfg_shift_type;

mlpx_selc   = hex2dec('2525');
mmac0       = hex2dec('557E');
mmac1       = hex2dec('29FF');
mmac2       = hex2dec('557E');
mmac3       = hex2dec('29FF');

%%%%  recombine cnt0,cnt1,cnt2,cnt3 max value  %%%%
%r8_value_low  = mod(in_num,256)+mod(intval,256)*2^8;
%r9_value_low  = floor(in_num/256)+floor(intval/256)*2^8;
%r8_value   = in_num;
%r9_value   = intval;
cnt0_value = in_num;
cnt1_value = intval;

r8_value_d     = in_num;
cfg_size_d     = cfg_size;
lm_step_addr   = 1;

lm_p0_addr = 0*1024;
lm_p1_addr = 1*1024;
lm_p2_addr = 2*1024;
lm_p3_addr = 3*1024;
lm_p4_addr = 4*1024;
lm_p5_addr = 5*1024;
lm_p6_addr = 6*1024;
lm_p7_addr = 7*1024;

%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%
%fid1= fopen('../../assembler/test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
fprintf(fid1,'//step1 -----------------------------------------\n');
%fprintf(fid1,'rst sel=reset,master0,pecore,regtab0,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1,'rst sel=reset,hub,regtab1,regtab2,regtab3,pecore\n');
% src1/scale_a/src2/scale_b/dst/size/(in_dtype,ou_dtype,shift,api_type)
fprintf(fid1,'ldm  r0, {r0-r6}\n');
%fprintf(fid1,'mov r1, r5 \n');
%fprintf(fid1,'lsr r1, #8 \n');
%fprintf(fid1,'mov r7, r6 \n');
%fprintf(fid1,'and r7, #0xFF \n');
%fprintf(fid1,'cmp r7, #0x01 \n');
%fprintf(fid1,'beq #5 \n');
%fprintf(fid1,'cmp r7, #0x02 \n');
%fprintf(fid1,'beq #5 \n');
%fprintf(fid1,'lsl r1, #5 \n');
%fprintf(fid1,'b #4 \n');
%fprintf(fid1,'lsl r1, #3 \n');
%fprintf(fid1,'b #2 \n');
%fprintf(fid1,'lsl r1, #4 \n');%r1:cfg_size*i_precision
fprintf(fid1,'mov r1, r5 \n');
fprintf(fid1,'andl r1, #0xFF00 \n');
fprintf(fid1,'lsr r1, #3 \n');%r1:cfg_size*32

fprintf(fid1,'mov r2, r6 \n');
fprintf(fid1,'and r2, #0xFF00 \n');%r2:api_type
%fprintf(fid1,'mov r3, r6 \n');
%fprintf(fid1,'lsr r3, #16 \n');
%fprintf(fid1,'andl r3, #0xFF \n');%r3:o_precision

fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=mem,wr=on\n');
fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_d);
%fprintf(fid1,'setrh r8, #%d   //S\n',cnt1_value);
fprintf(fid1,'mov  r8, r1 \n');
fprintf(fid1,'add r8, #0xFF \n');
fprintf(fid1,'lsr r8, #0x8 \n');
fprintf(fid1,'setrh r8, #0 \n');
fprintf(fid1,'setrl r10,#32   //SADDR\n');
%fprintf(fid1,'setr  r20,#%d   //P0-BASEADDR\n',i_addr);
fprintf(fid1,'mov r20, r0 \n');
fprintf(fid1,'andm r20,#0x7fff\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
fprintf(fid1,'setrh r17,#%d                \n',1*2^11+1*2^12); %sqrt signdet_en
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%fprintf(fid1,'setr  r15,#%d                \n',(0+in_mask*2^4)*2^8);
fprintf(fid1,'mov r15, r1 \n');
fprintf(fid1,'and r15, #0xFF \n');
fprintf(fid1,'lsl r15, #9 \n');

fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4,sel_dp0,dcl1\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setr  r10, #0x10000000  \n');
fprintf(fid1,'mov   r11, r10          \n');
fprintf(fid1,'setr  r22, #0x25250000 // SIGN_SELC    \n');
fprintf(fid1,'setr  r23, #0x20310000 // SHIFT_VALUE  \n');
fprintf(fid1,'setr  r24, #0x29FF557E // MMAC01       \n');
fprintf(fid1,'setr  r25, #0x29FF557E // MMAC23       \n');
fprintf(fid1,'setr  r26, #0x01A35E52 // SIGN_DET     \n');    
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//--------------slave config -------------\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',ceil(cfg_size_d/8)*16);
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'andl r7, #0xFF00 \n');
fprintf(fid1,'add r7, #0x700 \n');
fprintf(fid1,'lsr r7, #11 \n');
fprintf(fid1,'lsl r7, #4 \n');
fprintf(fid1,'movl r18, r7 \n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p0_addr);%z 
fprintf(fid1,'setrh r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p1_addr);%z 
fprintf(fid1,'setrl r21,#%d     //grp_oft_addr2[15: 0]\n',lm_p2_addr);%x0
fprintf(fid1,'setrh r21,#%d     //grp_oft_addr3[15: 0]\n',lm_p3_addr);%x0
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2,sqrten=1\n');  
fprintf(fid1,'dstm0 slave0,inband=512bit,outband=512bit\n');%% true input ori data is 256bit
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait master0,pe,slave0\n');

for iter=1:3
fprintf(fid1,'//step2 -----------------------------------------\n');
%fprintf(fid1,'rst sel=reset,regtab0,regtab1,regtab2,regtab3\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=mas0,p0=mem\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0l\n');
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=mem,rd0=on,wr=on\n');
fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_d);
fprintf(fid1,'mov  r7, r1 \n');
fprintf(fid1,'add r7, #0xFF \n');
fprintf(fid1,'lsr r7, #0x8 \n');
fprintf(fid1,'movl r8, r7 \n');
fprintf(fid1,'setrh r8, #0 \n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r19,#%d   //P0-DATLENGTH\n',2);      %256bit
if(mod(iter,2)==1)
fprintf(fid1,'setrl r20,#%d   //P00-BASEADDR\n',lm_p2_addr); %p0->lm
fprintf(fid1,'setrh r20,#%d   //P01-BASEADDR\n',lm_p3_addr);   
else
fprintf(fid1,'setrl r20,#%d   //P00-BASEADDR\n',lm_p4_addr); %p0->lm
fprintf(fid1,'setrh r20,#%d   //P01-BASEADDR\n',lm_p5_addr);   
end
fprintf(fid1,'setrl r21,#%d   //P02-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P03-BASEADDR\n',0);
fprintf(fid1,'setrh r17,#%d   //         div en\n',1*2^1);%p0p1 read data from localmemory
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setr  r22, #0x25250000 // SIGN_SELC    \n');
fprintf(fid1,'setr  r23, #0x2030001D // SHIFT_VALUE\n');
fprintf(fid1,'setr  r24, #0x29FF557E // MMAC01       \n');
fprintf(fid1,'setr  r25, #0x29FF557E // MMAC23       \n');
fprintf(fid1,'setr  r26, #0x01235052 // SIGN_DET\n');    
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//--------------slave config -------------\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',max(cfg_size_d,8));
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'andl r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x800 \n');
fprintf(fid1,'bgt #3 \n');
fprintf(fid1,'setrl r18,#8 \n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'lsr r7, #8 \n');
fprintf(fid1,'movl r18, r7 \n');

fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
if(mod(iter,2)==1)
fprintf(fid1,'setrl r20,#%d   //grp_oft_addr0[15: 0]\n',lm_p4_addr);%y 
fprintf(fid1,'setrh r20,#%d   //grp_oft_addr1[15: 0]\n',lm_p5_addr);%y 
else
fprintf(fid1,'setrl r20,#%d   //grp_oft_addr0[15: 0]\n',lm_p2_addr);%y 
fprintf(fid1,'setrh r20,#%d   //grp_oft_addr1[15: 0]\n',lm_p3_addr);%y 
end
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2\n'); % 
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');%% 
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait master0,pe,slave0\n');

fprintf(fid1,'//step3 -----------------------------------------\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=mem,rd0=on,rd1=on,wr=on\n');
fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_d);
fprintf(fid1,'mov  r7, r1 \n');
fprintf(fid1,'add r7, #0xFF \n');
fprintf(fid1,'lsr r7, #0x8 \n');
fprintf(fid1,'movl r8, r7 \n');

fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r19,#%d   //P0-DATLENGTH\n',2);      %256bit
fprintf(fid1,'setrl r20,#%d   //P00-BASEADDR\n',lm_p0_addr); %p0->lm
fprintf(fid1,'setrh r20,#%d   //P01-BASEADDR\n',lm_p1_addr);   
fprintf(fid1,'setrl r21,#%d   //P02-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P03-BASEADDR\n',0);
fprintf(fid1,'setrh r17,#%d   //         div en\n',3*2^1);%p0p1 read data from localmemory
fprintf(fid1,'setrl r18,#0    \n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r19,#%d   //P1-DATLENGTH\n',2);      %256bit
if(mod(iter,2)==1)
fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',lm_p4_addr); %p1->lm
fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',lm_p5_addr);   
else
fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',lm_p2_addr); %p1->lm
fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',lm_p3_addr);   
end
fprintf(fid1,'setrl r21,#%d   //P12-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P13-BASEADDR\n',0);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setr  r8,  #0x18000000 // CONST        \n');
fprintf(fid1,'setr  r22, #0x2525FFFF // SIGN_SELC    \n');
fprintf(fid1,'setr  r23, #0xA070001C // SHIFT_VALUE  \n');
fprintf(fid1,'setr  r24, #0x29FF557E // MMAC01       \n');
fprintf(fid1,'setr  r25, #0x29FF557E // MMAC23       \n');
fprintf(fid1,'setr  r26, #0x01235052 // SIGN_DET\n');    
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//--------------slave config -------------\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',max(cfg_size_d,8));
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'andl r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x800 \n');
fprintf(fid1,'bgt #3 \n');
fprintf(fid1,'setrl r18,#8 \n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'lsr r7, #8 \n');
fprintf(fid1,'movl r18, r7 \n');

fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#%d   //grp_oft_addr0[15: 0]\n',lm_p6_addr);%t  
fprintf(fid1,'setrh r20,#%d   //grp_oft_addr1[15: 0]\n',lm_p7_addr);%t  
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2\n'); % 
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');%% 
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait master0,pe,slave0\n');

fprintf(fid1,'//step4 -----------------------------------------\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=mem,rd0=on,rd1=on,wr=on\n');
fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_d);
fprintf(fid1,'mov  r8, r1 \n');
fprintf(fid1,'add r8, #0xFF \n');
fprintf(fid1,'lsr r8, #0x8 \n');
fprintf(fid1,'setrh r8, #0       \n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0011],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line1,elf[0001],efcs[00000010]\n');
fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r19,#%d   //P0-DATLENGTH\n',2);      %256bit
if(mod(iter,2)==1)
fprintf(fid1,'setrl r20,#%d   //P00-BASEADDR\n',lm_p2_addr);
fprintf(fid1,'setrh r20,#%d   //P01-BASEADDR\n',lm_p3_addr);   
else
fprintf(fid1,'setrl r20,#%d   //P00-BASEADDR\n',lm_p4_addr);
fprintf(fid1,'setrh r20,#%d   //P01-BASEADDR\n',lm_p5_addr);   
end
fprintf(fid1,'setrl r21,#%d   //P02-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P03-BASEADDR\n',0);
fprintf(fid1,'setrh r17,#%d                 \n',3*2); %p0p1 read data from localmemory
fprintf(fid1,'setrl r18,#0                  \n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r19,#%d   //P1-DATLENGTH\n',2);      %256bit
fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',lm_p6_addr);
fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',lm_p7_addr);   
fprintf(fid1,'setrl r21,#%d   //P12-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P13-BASEADDR\n',0);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setr  r22, #0x25250000 // SIGN_SELC    \n');
fprintf(fid1,'setr  r23, #0x2030001E // SHIFT_VALUE\n');
fprintf(fid1,'setr  r24, #0x29FF557E // MMAC01       \n');
fprintf(fid1,'setr  r25, #0x29FF557E // MMAC23       \n');
fprintf(fid1,'setr  r26, #0x01235052 // SIGN_DET\n');    
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//--------------slave config -------------\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',max(cfg_size_d,8));
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'andl r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x800 \n');
fprintf(fid1,'bgt #3 \n');
fprintf(fid1,'setrl r18,#8 \n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'lsr r7, #8 \n');
fprintf(fid1,'movl r18, r7 \n');

fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
if(mod(iter,2)==1)
fprintf(fid1,'setrl r20,#%d     //grp_oft_addr0[15: 0]\n',lm_p4_addr);%x1 grp2 
fprintf(fid1,'setrh r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p5_addr);%x1 grp3 
else
fprintf(fid1,'setrl r20,#%d     //grp_oft_addr0[15: 0]\n',lm_p2_addr);%x1 grp2 
fprintf(fid1,'setrh r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p3_addr);%x1 grp3 
end
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');%% 
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait master0,pe,slave0\n');
end

fprintf(fid1,'//step5 -----------------------------------------\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=mem\n');
fprintf(fid1,'mnts sel=pe,row=m0h,col=m0l\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');
fprintf(fid1,'mnts sel=mem,rd1=on\n');
fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_d);
fprintf(fid1,'mov  r8, r1 \n');
fprintf(fid1,'add r8, #0xFF \n');
fprintf(fid1,'lsr r8, #0x8 \n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
fprintf(fid1,'setrl r10,#32   //SADDR       \n');
fprintf(fid1,'setrl r19,#%d   //P0-DATLENGTH\n',0);     %iord 
%fprintf(fid1,'setr  r20,#%d   //P01-BASEADDR\n',i_addr);     %p0->A
fprintf(fid1,'mov  r20, r0   //P01-BASEADDR\n');
fprintf(fid1,'andm r20,#0x7fff\n');

fprintf(fid1,'setrl r21,#%d   //P02-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P03-BASEADDR\n',0);
fprintf(fid1,'setrh r17,#%d   //      div en\n',2^2+2^11+2^12);
fprintf(fid1,'setrl r18,#0                  \n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r19,#%d   //P1-DATLENGTH\n',2);      %256bit lm
fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',lm_p4_addr);    %p1->lm
fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',lm_p5_addr);    
fprintf(fid1,'setrl r21,#%d   //P12-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P13-BASEADDR\n',0);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4,sel_dp0,dcl1\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
%if(strcmp(cfg_check_type,'vector_sqrt_rcp'))
%    fprintf(fid1,'setr  r10, #0x00000001     \n');
%    fprintf(fid1,'mov   r11, r10             \n');
%end
fprintf(fid1,'cmp r2, #0 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'setr r10, #0x00000001 \n');
fprintf(fid1,'mov r11, r10 \n');

fprintf(fid1,'setr  r22, #0x25250000 // SIGN_SELC    \n');
%fprintf(fid1,'setr  r23, #0x2032%04x // SHIFT_VALUE\n',com_shift);
fprintf(fid1,'mov r23, r5 \n');
fprintf(fid1,'and r23, #0xFF \n');
fprintf(fid1,'setrh r23, #0x2032 \n');

fprintf(fid1,'setr  r24, #0x29FF557E // MMAC01       \n');
fprintf(fid1,'setr  r25, #0x29FF557E // MMAC23       \n');
%if(strcmp(cfg_check_type,'vector_sqrt_rcp'))
%    fprintf(fid1,'setr  r26, #0x81A35E52 // SIGN_DET\n');    
%else
%    fprintf(fid1,'setr  r26, #0x81A35252 // SIGN_DET\n');    
%end
fprintf(fid1,'cmp r2, #0 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'setr  r26, #0x81A35E52 // SIGN_DET\n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setr  r26, #0x81A35252 // SIGN_DET\n'); 
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
    %fprintf(fid1,'setr  r20,#%d   //address        \n',o_addr);
    fprintf(fid1,'mov r20,r4 \n');
    %fprintf(fid1,'setr  r18,#%d   //channel length \n',ou_num);
    fprintf(fid1,'mov r18, r5 \n');
    fprintf(fid1,'lsr r18, #8 \n');
    fprintf(fid1,'lsl r18, #2 \n');

    fprintf(fid1,'setrl r19,#1    //channel number \n');
    fprintf(fid1,'setr  r21,#0    //interval       \n');
    %fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
    fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1\n');

    fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
    fprintf(fid1,'wait master0,pe,iowr\n');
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
function vector_div_v1(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_precision    = 32;
o_precision    = 32;
i_addr_p0      = 0x18000;
i_addr_p1      = 0x0;
o_addr         = 0x30000;
cfg_shift_type = 0;
cfg_shift      = 22;
cfg_size       = 90;

cfg_check_type = {'vector_div','vector_offset'};
id=2;
cfg_check_type = 'vector_div'

cfg_offset     = 57432977;

%case_name = cfg_check_type{id};

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
in_num = ceil(cfg_size * i_precision /256);
in_mask= mod (cfg_size * i_precision, 256)/8;
ou_num = cfg_size * o_precision/8;
 
iow_bw=128*o_precision/i_precision;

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

switch (cfg_check_type)
  case 'vector_div'
      r8_value_d     = in_num;
      cfg_size_d     = cfg_size;
      lm_step_addr   = 1;
  case 'vector_offset'
      r8_value_d     = 1;
      cfg_size_d     = 1;
      lm_step_addr   = 0;
end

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
fprintf(fid1,'rst sel=reset,hub,regtab1,regtab2,regtab3,pecore\n');
% src1/scale_a/src2/scale_b/dst/size/(in_dtype,ou_dtype,shift,api_type)
fprintf(fid1,'ldm  r0, {r0-r6}\n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x100 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'mov r3, r5 \n');
fprintf(fid1,'andl r3, #0xFF00 \n');
fprintf(fid1,'add r3, #0x700 \n');
fprintf(fid1,'lsr r3, #11 \n');%r3:r8_value_d
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrl r3, #0x1 \n');

fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
%if(strcmp(cfg_check_type,'vector_div'))
%    fprintf(fid1,'setrh r8, #0x8000\n');
%    fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=reg\n');
%else
%    fprintf(fid1,'setr r8, #0x%x\n',cfg_offset);
%    fprintf(fid1,'mnts sel=mas0,p0=reg,p1=reg\n');
%end
fprintf(fid1,'mov r7,r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x00 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'mov r8, r1 \n');
fprintf(fid1,'mnts sel=mas0,p0=reg,p1=reg\n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrh r8, #0x8000\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=reg\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=mem,wr=on\n');

fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_d);
%fprintf(fid1,'setrh r8, #%d   //S\n',cnt1_value);
%if(strcmp(cfg_check_type,'vector_div'))
%    fprintf(fid1,'setrl r10,#32   //SADDR\n');
%    fprintf(fid1,'setr  r20,#%d   //P0-BASEADDR\n',i_addr_p0);
%end
fprintf(fid1,'setrh r8, #0 \n');
fprintf(fid1,'movl r8, r3 \n');
fprintf(fid1,'mov r7,r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x100 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrl r10, #32 \n');
fprintf(fid1,'mov r20, r0 \n');
fprintf(fid1,'andm r20,#0x7fff\n');

fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
fprintf(fid1,'setrh r17,#%d                \n',1*2^11);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4,sel_dp0,dcl1\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setrh r10,  #0x8000  \n');
fprintf(fid1,'mov r11,r10          \n');
fprintf(fid1,'setrl r22, #0xFFFF     // SIGN_SELC \n');
fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0x2031     // SHIFT_MODE \n');
fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x5E52     // SIGN_DET\n');    
fprintf(fid1,'setrh r26, #0x01A3                \n');
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//--------------slave config -------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',ceil(cfg_size_d/8)*16);
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrl r18, #16 \n');
fprintf(fid1,'b #7 \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'andl r7, #0xFF00 \n');
fprintf(fid1,'add r7, #0x700 \n');
fprintf(fid1,'lsr r7, #11 \n');
fprintf(fid1,'lsl r7, #4 \n');
fprintf(fid1,'movl r18, r7 \n');

fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p0_addr);%xi grp0 grp1
fprintf(fid1,'setrh r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p1_addr);%xi grp0 grp1
fprintf(fid1,'setrl r21,#%d     //grp_oft_addr2[15: 0]\n',lm_p2_addr);%d  grp2
fprintf(fid1,'setrh r21,#%d     //grp_oft_addr3[15: 0]\n',lm_p3_addr);%d  grp3
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2,diven=1\n'); % 
fprintf(fid1,'dstm0 slave0,inband=512bit,outband=512bit\n');%% true input ori data is 256bit
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait master0,pe,slave0\n');

for iter=1:3
fprintf(fid1,'//step2 -----------------------------------------\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'setrl r8, #0x2000   \n');
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem,p2=reg\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=mem,rd0=on,rd1=on,wr=on\n');
fprintf(fid1,'//-------------- master config -----------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_d);
fprintf(fid1,'movl r8, r3 \n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r19,#%d   //P0-DATLENGTH\n',2);      %256bit
fprintf(fid1,'setrl r20,#%d   //P00-BASEADDR\n',lm_p0_addr); %p0->lm
fprintf(fid1,'setrh r20,#%d   //P01-BASEADDR\n',lm_p1_addr);   

fprintf(fid1,'setrl r17,#%d   //p2 load bias en\n',2^13);
fprintf(fid1,'setrh r17,#%d   //               \n',3*2^1+0*2^4);


fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r19,#%d   //P1-DATLENGTH\n',2);      %256bit
if(mod(iter,2)==1)
fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',lm_p2_addr); %p1->lm
fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',lm_p3_addr);   
else
fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',lm_p6_addr);
fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',lm_p7_addr);   
end
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setrl r22, #0xFFFF     // SIGN_SELC  \n');
fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX  \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0xB070     // SHIFT_MODE \n');
fprintf(fid1,'setrl r23, #0x001E     // SHIFT_VALUE\n');
fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x5252     // SIGN_DET\n');    
fprintf(fid1,'setrh r26, #0x0123               \n');


fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//--------------slave config -------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',max(cfg_size_d,8));
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrl r18, #8 \n');
fprintf(fid1,'b #8 \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'lsr r7, #8 \n');
fprintf(fid1,'cmp r7, #0x8 \n');
fprintf(fid1,'bgt #3 \n');
fprintf(fid1,'setrl r18, #8 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'movl r18, r7 \n');

fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');

fprintf(fid1,'setrl r20,#%d   //grp_oft_addr0[15: 0]\n',lm_p4_addr);%y grp4 
fprintf(fid1,'setrh r20,#%d   //grp_oft_addr1[15: 0]\n',lm_p5_addr);%y grp5 
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2\n');% 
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
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
if(iter==3)
        fprintf(fid1,'setrl r8, #%d   //S\n',1);
        fprintf(fid1,'setrh r8, #%d   //S\n',1);
        %fprintf(fid1,'setrl r9, #%d   //S\n',r8_value_d);
        fprintf(fid1,'mov r9, r3 \n');
else
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_d);
fprintf(fid1,'mov r8, r3 \n');
end
fprintf(fid1,'ares mode=master0,sel=select0,chs[0011],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line1,elf[0001],efcs[00000010]\n');
fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r19,#%d   //P0-DATLENGTH\n',2);      %256bit
fprintf(fid1,'setrl r20,#%d   //P00-BASEADDR\n',lm_p4_addr);
fprintf(fid1,'setrh r20,#%d   //P01-BASEADDR\n',lm_p5_addr);   


fprintf(fid1,'setrh r17,#%d                 \n',3*2); %p0p1 read data from localmemory
if(iter==3)
        fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000001]\n');
else
        fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
end
fprintf(fid1,'setrl r19,#%d   //P1-DATLENGTH\n',2);      %256bit
if(mod(iter,2)==1)
fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',lm_p2_addr);
fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',lm_p3_addr);   
else
fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',lm_p6_addr);
fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',lm_p7_addr);   
end


fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');

fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0xA070     // SHIFT_MODE \n');
fprintf(fid1,'setrl r23, #0x001E     // SHIFT_VALUE\n');
fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x5052     // SIGN_DET\n');    
fprintf(fid1,'setrh r26, #0x0123               \n');
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//--------------slave config -------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',max(cfg_size_d,8));
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrl r18, #8 \n');
fprintf(fid1,'b #8 \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'lsr r7, #8 \n');
fprintf(fid1,'cmp r7, #0x8 \n');
fprintf(fid1,'bgt #3 \n');
fprintf(fid1,'setrl r18, #8 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'movl r18, r7 \n');

fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');

if(mod(iter,2)==1)
fprintf(fid1,'setrl r20,#%d     //grp_oft_addr0[15: 0]\n',lm_p6_addr);%x1 grp2 
fprintf(fid1,'setrh r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p7_addr);%x1 grp3 
else
fprintf(fid1,'setrl r20,#%d     //grp_oft_addr0[15: 0]\n',lm_p2_addr);%x1 grp2 
fprintf(fid1,'setrh r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p3_addr);%x1 grp3 
end
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2\n'); % 
if(iter == 3)
  fprintf(fid1,'dstm0 slave0,inband=256bit,outband=128bit\n');%%
else
  fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');%% 
end
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait master0,pe,slave0\n');
end

fprintf(fid1,'//step4 -----------------------------------------\n');
fprintf(fid1,'//-------------- connect -----------------\n');
%if(strcmp(cfg_check_type,'vector_div'))
%    fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p2\n');
%    fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=mem,p2=iord1\n');
%else
%    fprintf(fid1,'mnts sel=iord,ch1=m0p2\n');
%    fprintf(fid1,'setr r8, #0x%x\n',cfg_offset);
%    fprintf(fid1,'mnts sel=mas0,p0=reg,p1=mem,p2=iord1\n');
%end
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x0 \n');
fprintf(fid1,'beq #5 \n');
fprintf(fid1,'mnts sel=iord,ch1=m0p2\n');
fprintf(fid1,'mov r8, r1 \n');
fprintf(fid1,'mnts sel=mas0,p0=reg,p1=mem,p2=iord1\n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p2\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=mem,p2=iord1\n');


fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');
fprintf(fid1,'mnts sel=mem,rd1=on\n');
fprintf(fid1,'//-------------- master config -----------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',ceil(cfg_size * i_precision /128));
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'andl r7, #0xFF00 \n');
fprintf(fid1,'add r7, #0x300 \n');
fprintf(fid1,'lsr r7, #10 \n');
fprintf(fid1,'movl r8, r7 \n');

fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'setrl r10,#16    //SADDR\n');

%fprintf(fid1,'setr  r20,#%d   //P01-BASEADDR\n',i_addr_p0);     %p0->B  
fprintf(fid1,'mov  r20, r0 \n');   
fprintf(fid1,'andm r20,#0x7fff\n');

fprintf(fid1,'setrl r17,#%d   //p2 load bias en\n',0*2^13);
fprintf(fid1,'setrh r17,#%d   //         div en\n',2^2+2^4+2^11+2^13);
%fprintf(fid1,'setr  r14,#%d   //P0-BASEADDR\n',i_addr_p1);      %p2->A
fprintf(fid1,'mov r14, r2 \n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%if(strcmp(cfg_check_type,'vector_div'))
%    fprintf(fid1,'setrl r10,#1    //SADDR\n');
%else
%    fprintf(fid1,'setrl r10,#0    //SADDR\n');
%end
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF00 \n');
fprintf(fid1,'cmp r7, #0x0 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrl r10, #0 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrl r10, #1 \n');


fprintf(fid1,'setrl r19,#%d   //P1-DATLENGTH\n',1);      %256bit
fprintf(fid1,'setr r20,#%d    //P01-BASEADDR\n',lm_p6_addr);    %p1->lm


fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour7,sel_dp0,dcl1\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');

fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0x2072     // SHIFT_MODE \n');
%fprintf(fid1,'setrl r23, #0x%x       // SHIFT_VALUE\n',com_shift);
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'movl r23, r7 \n');

fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x5252     // SIGN_DET\n');    
fprintf(fid1,'setrh r26, #0x01A3               \n');


fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
    fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%    fprintf(fid1,'setr  r20,#%d   //address\n',o_addr);
    fprintf(fid1,'mov r20, r4 \n');
%    fprintf(fid1,'setr  r18,#%d   //channel length\n',ou_num);
    fprintf(fid1,'mov r18, r5 \n');
    fprintf(fid1,'andl r18, #0xFF00 \n');
    fprintf(fid1,'lsr r18, #6 \n');

    fprintf(fid1,'setrl r19,#1    //channel number\n');


    %fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
    fprintf(fid1,'iowr bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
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
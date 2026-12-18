function vector_exp_param(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%input    1bit-sign     7bit-inte     25bit-frac
%output   1bit-sign     8bit-inte     23bit-frac
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
%i_addr      = 1    ;
%length      = 1024   ;

%o_addr      = 16384  ;
%-----------------------------
%i_precision = 32   ;%fix Q7,25
%-----------------------------

case_name   = 'vector_exp';

data_golden=[];

tayler_coeff = [57364 ,446161 ,2008107 , 5813551, 8388575];
%{
for i=1:length
	x = floor(data_in(i)*774541002/2^31 + 0.5);
    e = floor(x/2^23);
	e = e+1;
	x = mod(x,2^23);
	x = x - 8388608;%0x800000;

    if 0
	    y=tayler_coeff(1);
	    for j=1:4
	      y=floor(y*x/2^23+0.5) + tayler_coeff(1+j);
	    end
	    y=floor(y*(2^e));
    else
	    y=tayler_coeff(1);
	    for j=1:3
	      y=floor((y*x*2^7+tayler_coeff(1+j)*2^30)/2^30+0.5);
	    end
	    y=floor((y*x*2^7+tayler_coeff(5)*2^30)/2^(30-e)+0.5);
    end

	data_golden = [data_golden y];
end
%}


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
intval=0;
%signdet = 1;
%loadio  = 1;
%com_shift = cfg_shift+64*cfg_shift_type;

mlpx_selc   = hex2dec('2525');
mmac0       = hex2dec('557E');
mmac1       = hex2dec('29FF');
mmac2       = hex2dec('557E');
mmac3       = hex2dec('29FF');

%in_num = ceil(length*32/256);
%ou_num = length*32/8;
intval=0;

stride = 1024*256/32; %8K

%%%%  recombine cnt0,cnt1,cnt2,cnt3 max value  %%%%
%r8_value_low = mod(in_num,256)+mod(intval,256)*2^8;
%r9_value_low = floor(in_num/256)+floor(intval/256)*2^8;
%cnt0_value = in_num;
cnt1_value = intval;

lm_p0_addr = 0*1024;
lm_p1_addr = 1*1024;
lm_p2_addr = 2*1024;
lm_p3_addr = 3*1024;
lm_p4_addr = 4*1024;
lm_p5_addr = 5*1024;
lm_p6_addr = 6*1024;
lm_p7_addr = 7*1024;

%{
uint32_t src, dst, size;
uint32_t size_bak = size; // r5
uint32_t offset = 0; // r6;
for (; offset < size_bak; )
{
  size = min(size_bak - offset, 2048);   //r2

  ....

  src += 2048*4; // r0
  dst += 2048*4; // r1
  offset += 2048; // r6
}
%}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%fid1= fopen('test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);

%r0-i_addr,r1-o_addr,r2-length
fprintf(fid1,'ldm  r0, {r0-r4}\n');

% !!!loop 
fprintf(fid1,'mov r5,r2\n');
fprintf(fid1,'mov r6,#0\n');
fprintf(fid1,'__loop_split_size:\n');
fprintf(fid1,'mov r2,r5\n');
fprintf(fid1,'sub r2,r6\n');
fprintf(fid1,'cmp r2,#%d\n',stride);
fprintf(fid1,'cmovgt r2,#%d\n',stride);

%in_num = ceil(length*32/256);
%ou_num = length*32/8;
fprintf(fid1,'mov r3,r2\n');
fprintf(fid1,'lsl r3,#5\n');
fprintf(fid1,'add r3,#255\n');
fprintf(fid1,'lsr r3,#8\n');

fprintf(fid1,'mov r4,r2\n');
fprintf(fid1,'lsl r4,#5\n');
fprintf(fid1,'lsr r4,#3\n');

fprintf(fid1,'//step1 -----------------------------------------\n');
fprintf(fid1,'rst  sel=reset,hub,pecore,regtab1,regtab2,regtab3\n'); 
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
fprintf(fid1,'setr r8, #%d\n',774541002);
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=reg\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=mem,wr=on\n');
fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
fprintf(fid1,'movl r8, r3\n');
fprintf(fid1,'setrh r8, #%d   //S\n',cnt1_value);
fprintf(fid1,'setrl r10,#32   //SADDR\n');
%fprintf(fid1,'setrl r20,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
%fprintf(fid1,'setrh r20,#%d                \n',floor(i_addr/2^16));
fprintf(fid1,'mov r20,r0\n');
fprintf(fid1,'andm r20,#0x7fff\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1,dcl2\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
%fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r22, #0x0000     // SIGN_SELC \n');
fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0x0030     // SHIFT_MODE \n');
fprintf(fid1,'setrl r23, #0x001F     // SHIFT_VALUE\n');
fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x5052     // SIGN_DET\n');    
fprintf(fid1,'setrh r26, #0x0123                \n');
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//--------------slave config -------------\n');
%fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',ceil(length/8)*16);
fprintf(fid1,'mov r7,r2\n');
fprintf(fid1,'add r7,#7\n');
fprintf(fid1,'lsr r7,#3\n');
fprintf(fid1,'lsl r7,#4\n');
fprintf(fid1,'movl r18,r7\n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p0_addr);   %%frac
fprintf(fid1,'setrh r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p1_addr);%%frac
fprintf(fid1,'setrl r21,#%d     //grp_oft_addr2[15: 0]\n',lm_p6_addr);%%inter
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2,exen=1\n'); % 
fprintf(fid1,'dstm0 slave0,inband=512bit,outband=512bit\n');
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait slave0\n');

fprintf(fid1,'//step2 -----------------------------------------\n');
%fprintf(fid1,'rst sel=reset,master0,pecore,regtab0,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'setr r8, #%d\n',tayler_coeff(1));
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=reg\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=mem,rd0=on,rd1=on,wr=on\n');
fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
fprintf(fid1,'movl r8, r3\n');
fprintf(fid1,'setrh r8, #%d   //S\n',cnt1_value);
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r19,#%d   //P0-DATLENGTH\n',2);      %256bit
fprintf(fid1,'setrl r20,#%d   //P00-BASEADDR\n',lm_p0_addr); %p0->lm
fprintf(fid1,'setrh r20,#%d   //P01-BASEADDR\n',lm_p1_addr);   
fprintf(fid1,'setrl r21,#%d   //P02-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P03-BASEADDR\n',0);
fprintf(fid1,'setrh r17,#%d                 \n',1*2^1); %p0p1 read data from localmemory
fprintf(fid1,'setrl r18,#0                  \n'); 
%fprintf(fid1,'setrl r17,#%d   //p2 load bias en\n',2^13);
%fprintf(fid1,'setr  r14,#%d   //P2-BASEADDR\n',0);           %p2->reg
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%fprintf(fid1,'setrl r19,#%d   //P1-DATLENGTH\n',2);      %256bit
%fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',2048);
%fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',0);   
%fprintf(fid1,'setrl r21,#%d   //P12-BASEADDR\n',0);
%fprintf(fid1,'setrh r21,#%d   //P13-BASEADDR\n',0);
%fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4,dcl5\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1,dcl2\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setr  r8,  #%d                      \n',tayler_coeff(2));
%fprintf(fid1,'setrl r22, #0x0000     // SIGN_SELC \n');
%fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0xA070     // SHIFT_MODE \n');
fprintf(fid1,'setrl r23, #0x001E     // SHIFT_VALUE\n');
%fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
%fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
%fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
%fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x5252     // SIGN_DET\n');    
fprintf(fid1,'setrh r26, #0x0123                \n');
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//--------------slave config -------------\n');
%fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',length);
fprintf(fid1,'movl r18,r2\n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p2_addr);   %%frac
fprintf(fid1,'setrh r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p3_addr);%%frac
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2\n'); % 
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait slave0\n');

fprintf(fid1,'//step3 -----------------------------------------\n');
%fprintf(fid1,'rst sel=reset,master0,pecore,regtab0,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem  \n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=mem,rd0=on,rd1=on,wr=on\n');
fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
fprintf(fid1,'movl r8, r3\n');
fprintf(fid1,'setrh r8, #%d   //S\n',cnt1_value);
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r19,#%d   //P0-DATLENGTH\n',2);      %256bit
fprintf(fid1,'setrl r20,#%d   //P00-BASEADDR\n',lm_p0_addr);
fprintf(fid1,'setrh r20,#%d   //P01-BASEADDR\n',lm_p1_addr);   
fprintf(fid1,'setrl r21,#%d   //P02-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P03-BASEADDR\n',0);
fprintf(fid1,'setrh r17,#%d                 \n',3*2^1); %p0p1 read data from localmemory
fprintf(fid1,'setrl  r18,#0                 \n'); 
%fprintf(fid1,'setrl r17,#%d   //p2 load bias en\n',2^13);
%fprintf(fid1,'setr  r14,#%d   //P2-BASEADDR\n',0);           %p2->reg
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r19,#%d   //P1-DATLENGTH\n',2);      %256bit
fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',lm_p2_addr);
fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',lm_p3_addr);   
fprintf(fid1,'setrl r21,#%d   //P12-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P13-BASEADDR\n',0);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
%fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr  r8,  #%d                      \n',tayler_coeff(3));
%fprintf(fid1,'setrl r22, #0x0000     // SIGN_SELC \n');
%fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0xA070     // SHIFT_MODE \n');
fprintf(fid1,'setrl r23, #0x001E     // SHIFT_VALUE\n');
%fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
%fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
%fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
%fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x5252     // SIGN_DET\n');    
fprintf(fid1,'setrh r26, #0x0123                \n');
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//--------------slave config -------------\n');
%fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',length);
fprintf(fid1,'movl r18,r2\n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p4_addr);   %%frac
fprintf(fid1,'setrh r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p5_addr);%%frac
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2\n'); % 
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait slave0\n');

fprintf(fid1,'//step4 -----------------------------------------\n');
%fprintf(fid1,'rst sel=reset,master0,pecore,regtab0,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=mem,rd0=on,rd1=on,wr=on\n');
fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
fprintf(fid1,'movl r8, r3\n');
fprintf(fid1,'setrh r8, #%d   //S\n',cnt1_value);
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r19,#%d   //P0-DATLENGTH\n',2);      %256bit
fprintf(fid1,'setrl r20,#%d   //P00-BASEADDR\n',lm_p0_addr);
fprintf(fid1,'setrh r20,#%d   //P01-BASEADDR\n',lm_p1_addr);   
fprintf(fid1,'setrl r21,#%d   //P02-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P03-BASEADDR\n',0);
fprintf(fid1,'setrh r17,#%d                 \n',3*2^1); %p0p1 read data from localmemory
fprintf(fid1,'setrl r18,#0                  \n'); 
%fprintf(fid1,'setrl r17,#%d   //p2 load bias en\n',2^13);
%fprintf(fid1,'setr  r14,#%d   //P2-BASEADDR\n',0);           %p2->reg
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r19,#%d   //P1-DATLENGTH\n',2);      %256bit
fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',lm_p4_addr);
fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',lm_p5_addr);   
fprintf(fid1,'setrl r21,#%d   //P12-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P13-BASEADDR\n',0);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
%fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr  r8,  #%d                      \n',tayler_coeff(4));
%fprintf(fid1,'setrl r22, #0x0000     // SIGN_SELC \n');
%fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0xA070     // SHIFT_MODE \n');
fprintf(fid1,'setrl r23, #0x001E     // SHIFT_VALUE\n');
%fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
%fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
%fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
%fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x5252     // SIGN_DET\n');    
fprintf(fid1,'setrh r26, #0x0123                \n');
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//--------------slave config -------------\n');
%fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',length);
fprintf(fid1,'movl r18,r2\n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p2_addr);   %%frac
fprintf(fid1,'setrh r20,#%d     //grp_oft_addr1[15: 0]\n',lm_p3_addr);%%frac
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=2\n'); % 
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait slave0\n');

fprintf(fid1,'//step5 -----------------------------------------\n');
%fprintf(fid1,'rst sel=reset,master0,pecore,regtab0,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=mem,rd0=on,rd1=on\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');
fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
fprintf(fid1,'movl r8, r3\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r19,#%d   //P0-DATLENGTH\n',3);      %512bit
fprintf(fid1,'setrl r21,#%d   //P02-BASEADDR\n',lm_p6_addr);
fprintf(fid1,'setrh r21,#%d   //P03-BASEADDR\n',0);
fprintf(fid1,'setrl r20,#%d   //P00-BASEADDR\n',lm_p0_addr);
fprintf(fid1,'setrh r20,#%d   //P01-BASEADDR\n',lm_p1_addr);   
fprintf(fid1,'setrh r17,#%d                 \n',3*2+2^5); %p0p1 read data from localmemory
fprintf(fid1,'setrl r18,#0                  \n'); 
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r19,#%d   //P1-DATLENGTH\n',2);      %256bit
fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',lm_p2_addr);
fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',lm_p3_addr);   
fprintf(fid1,'setrl r21,#%d   //P12-BASEADDR\n',0);
fprintf(fid1,'setrh r21,#%d   //P13-BASEADDR\n',0);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4,sel_dp0,dcl1\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
%fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr  r8,  #%d                      \n',tayler_coeff(5));
%fprintf(fid1,'setrl r22, #0x0000     // SIGN_SELC \n');
%fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0xA071     // SHIFT_MODE \n');
fprintf(fid1,'setrl r23, #0x001D     // SHIFT_VALUE\n');
%fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
%fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
%fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
%fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x5252     // SIGN_DET\n');    
fprintf(fid1,'setrh r26, #0x01A3                \n');
fprintf(fid1,'dprc  intgnet=2,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
    %fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
    %fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
    %fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));
    fprintf(fid1,'mov r20,r1\n');
    %fprintf(fid1,'setrl r18,#%d   //channel length low  16bit\n',mod(ou_num,2^16));
    %fprintf(fid1,'setrh r18,#%d   //channel length high 16bit\n',floor(ou_num/2^16));
    fprintf(fid1,'mov r18,r4\n');
    fprintf(fid1,'setrl r19,#1    //channel number\n');
    fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
    fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
    fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',256);
    fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
    fprintf(fid1,'wait iowr,pe,master0\n');
    %fprintf(fid1,'wait interrupt\n');
%fprintf(fid1,'mov r0,#0\n');
%fprintf(fid1,'b lr\n');

% !!!loop 
fprintf(fid1,'add r0,#%d\n',stride*4);
fprintf(fid1,'add r1,#%d\n',stride*4);
fprintf(fid1,'add r6,#%d\n',stride);
fprintf(fid1,'cmp r6,r5\n');
fprintf(fid1,'blt __loop_split_size\n');

fprintf(fid1,'mov r7,r0\n');
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');

fclose(fid1);
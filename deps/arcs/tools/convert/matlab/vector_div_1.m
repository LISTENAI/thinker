%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_precision    = 32;
o_precision    = 32;
i_addr_p0      = 0x34000;
i_addr_p1      = 0x30000;
o_addr         = 0x38400;
cfg_shift_type = 0;
cfg_shift      = 4;
cfg_size       = 1024;

cfg_check_type = {'vector_div'};
id=1;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
in_num = ceil(cfg_size * i_precision /64);
in_mask= mod (cfg_size * i_precision, 64)/8;
ou_num = cfg_size * o_precision/8;
 
if(i_precision==8)
    iow_bw=64*o_precision/i_precision/2;
else
    iow_bw=64*o_precision/i_precision;
end

iter=3;
intval=0;
signdet = 1;
com_shift = cfg_shift+64*cfg_shift_type;

%%%%  recombine cnt0,cnt1,cnt2,cnt3 max value  %%%%
r8_value_low  = mod(in_num,256)+mod(intval,256)*2^8;
r9_value_low  = floor(in_num/256)+floor(intval/256)*2^8;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fid1= fopen('./test.s','w');
fprintf(fid1,'//step1 -----------------------------------------\n');
fprintf(fid1,'//memory -----------------------------------------\n');
fprintf(fid1,'memc  mode=1,access=1,grp0=1,grp1=1\n');%grp0 B_d grp1:x0
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=p-rd0,rd=iord0\n');
fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0\n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0\n');

fprintf(fid1,'setrl r8, #0x0000       \n');
fprintf(fid1,'setrh r8, #0x8000       \n');
fprintf(fid1,'mnts sel=mas0-2,p1-iodat=r8  \n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=slv0,din=pe\n');
fprintf(fid1,'mnts sel=grp0,lmwr=s0_0\n');
fprintf(fid1,'mnts sel=grp1,lmwr=s0_1\n');

fprintf(fid1,'//-------------- master config ---------------\n');
fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
fprintf(fid1,'setrl r10,#8    //SADDR\n');
fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr_p0,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr_p0/2^16));
fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
fprintf(fid1,'ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%fprintf(fid1,'setrl r10,#8   //SADDR\n');
%fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr_p1,2^16));
%fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr_p1/2^16));
%fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r15,#%d                \n',(0+in_mask*2^4)*2^8);
fprintf(fid1,'setrh r17,#%d                \n',signdet*2^11);
fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour4\n');

fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setrh r23, #0       // SHIFT \n');
fprintf(fid1,'setrl r23, #0xa080  // PER CH\n');
fprintf(fid1,'setrl r24, #0x2202  // MMAC0 \n');  
fprintf(fid1,'setrl r25, #0x0f0f\n');
fprintf(fid1,'setrh r25, #0x0f0f\n');
fprintf(fid1,'setrl r26, #0xc022\n');
fprintf(fid1,'setrh r26, #0x0023\n');
fprintf(fid1,'dprc  mmac0=1\n');
fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3\n');
fprintf(fid1,'//--------------slave config--------------\n');
fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',ceil(cfg_size/2)*4);
fprintf(fid1,'setrh r18,#0      //W[31:16]\n');
fprintf(fid1,'setrl r19,#1      //H[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //H[31:16]\n');
fprintf(fid1,'setrl r20,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r20,#0      //C[31:16]\n');
fprintf(fid1,'setrl r21,#0      //local memory base address\n');
fprintf(fid1,'setrh r21,#0x10   //div en\n');
fprintf(fid1,'dstm0 slave0,mode=normal,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=128bit,outband=128bit\n');
fprintf(fid1,'//------------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait slave0\n');

%%%%%%%%%%loop%%%%%%%%%%
for n=1:iter
    fprintf(fid1,'//step2 -----------------------------------------\n');
    fprintf(fid1,'//memory -----------------------------------------\n');
    if mod(n,2)==1
        fprintf(fid1,'memc  mode=1,access=1,grp0=1,grp1=1,grp2=1\n');%grp0 B_d grp1:x0 grp2:y grp3:x1
        fprintf(fid1,'//-------------- connect -----------------\n');
        fprintf(fid1,'mnts sel=mas0-1,p0-lmdat0=grp0\n');
        fprintf(fid1,'mnts sel=mas0-2,p1-lmdat0=grp1\n');
        fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
        fprintf(fid1,'mnts sel=slv0,din=pe\n');
        fprintf(fid1,'mnts sel=grp0,lmrd=m0p0_0\n');
        fprintf(fid1,'mnts sel=grp1,lmrd=m0p0_1\n');
        fprintf(fid1,'mnts sel=grp2,lmwr=s0_0\n');
    else
        fprintf(fid1,'memc  mode=1,access=1,grp0=1,grp3=1,grp2=1\n');%grp0 B_d grp1:x0 grp2:y grp3:x1
        fprintf(fid1,'//-------------- connect -----------------\n');
        fprintf(fid1,'mnts sel=mas0-1,p0-lmdat0=grp0\n');
        fprintf(fid1,'mnts sel=mas0-2,p1-lmdat0=grp3\n');
        fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
        fprintf(fid1,'mnts sel=slv0,din=pe\n');
        fprintf(fid1,'mnts sel=grp0,lmrd=m0p0_0\n');
        fprintf(fid1,'mnts sel=grp3,lmrd=m0p0_1\n');
        fprintf(fid1,'mnts sel=grp2,lmwr=s0_0\n');
    end
    
    fprintf(fid1,'//-------------- master config ---------------\n');
    fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
    fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
    fprintf(fid1,'setrl r10,#1    //SADDR\n');
    fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(0,2^16));
    fprintf(fid1,'setrh r14,#%d                \n',floor(0/2^16));
    fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
    fprintf(fid1,'ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
    fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
    fprintf(fid1,'setrl r10,#1   //SADDR\n');
    fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(0,2^16));
    fprintf(fid1,'setrh r14,#%d                \n',floor(0/2^16));
    fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
    %fprintf(fid1,'setrl r15,#%d                \n',(0+in_mask*2^4)*2^8);
    fprintf(fid1,'setrl r15,#%d                \n',0);
    fprintf(fid1,'setrh r17,#%d                \n',0);
    fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour5\n');
    
    fprintf(fid1,'//-------------- pe config ---------------\n');
    fprintf(fid1,'setrh r23, #30      // SHIFT \n');
    fprintf(fid1,'setrl r23, #0x0040  // DIV_EN\n');
    fprintf(fid1,'setrl r24, #0x2202  // MMAC0 \n');  
    fprintf(fid1,'setrl r25, #0x0f0f\n');
    fprintf(fid1,'setrh r25, #0x0f0f\n');
    fprintf(fid1,'setrl r26, #0xc022\n');
    fprintf(fid1,'setrh r26, #0x0023\n');
    
    %fprintf(fid1,'setrl r0, #0x0000       // INIT_ACCU \n');
    %fprintf(fid1,'setrh r0, #0x0000       // INIT_ACCU \n');
    %fprintf(fid1,'setrl r1, #0x0000       // INIT_ACCU \n');
    %fprintf(fid1,'setrh r1, #0x2000       // INIT_ACCU \n');
    %fprintf(fid1,'seti reg_mode,reg=r0\n');
    fprintf(fid1,'setrl r8, #0x0000       // INIT_BIAS \n');
    fprintf(fid1,'setrh r8, #0x0000       // INIT_BIAS \n');
    fprintf(fid1,'setrl r9, #0x0000       // INIT_BIAS \n');
    fprintf(fid1,'setrh r9, #0x2000       // INIT_BIAS \n');
    
    fprintf(fid1,'dprc  mmac0=1\n');
    fprintf(fid1,'dprc  comshift=l4,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3,intgnet=l5,intgnet-mode=2\n');
    fprintf(fid1,'//--------------slave config--------------\n');
    fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',cfg_size);
    fprintf(fid1,'setrh r18,#0      //W[31:16]\n');
    fprintf(fid1,'setrl r19,#1      //H[15: 0]\n');
    fprintf(fid1,'setrh r19,#0      //H[31:16]\n');
    fprintf(fid1,'setrl r20,#1      //C[15: 0]\n');
    fprintf(fid1,'setrh r20,#0      //C[31:16]\n');
    fprintf(fid1,'setrl r21,#0      //local memory base address\n');
    fprintf(fid1,'setrh r21,#0      //div en\n');
    fprintf(fid1,'dstm0 slave0,mode=normal,precision=2\n');
    fprintf(fid1,'dstm0 slave0,inband=64bit,outband=64bit\n');
    fprintf(fid1,'//------------------------------------------------\n');
    fprintf(fid1,'init start-master0\n');
    fprintf(fid1,'wait slave0\n');
    
    fprintf(fid1,'//step3 -----------------------------------------\n');
    fprintf(fid1,'//memory -----------------------------------------\n');
    if mod(n,2)==1
        fprintf(fid1,'memc  mode=1,access=1,grp1=1,grp2=1,grp3=1\n');%grp0 B_d grp1:x0 grp2:y grp3:x1
        fprintf(fid1,'//-------------- connect -----------------\n');
        fprintf(fid1,'mnts sel=mas0-1,p0-lmdat0=grp1\n');
        fprintf(fid1,'mnts sel=mas0-2,p1-lmdat0=grp2\n');
        fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
        fprintf(fid1,'mnts sel=slv0,din=pe\n');
        fprintf(fid1,'mnts sel=grp1,lmrd=m0p0_0\n');
        fprintf(fid1,'mnts sel=grp2,lmrd=m0p0_1\n');
        fprintf(fid1,'mnts sel=grp3,lmwr=s0_0\n');
    else
        fprintf(fid1,'memc  mode=1,access=1,grp3=1,grp2=1,grp1=1\n');%grp0 B_d grp1:x0 grp2:y grp3:x1
        fprintf(fid1,'//-------------- connect -----------------\n');
        fprintf(fid1,'mnts sel=mas0-1,p0-lmdat0=grp3\n');
        fprintf(fid1,'mnts sel=mas0-2,p1-lmdat0=grp2\n');
        fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
        fprintf(fid1,'mnts sel=slv0,din=pe\n');
        fprintf(fid1,'mnts sel=grp3,lmrd=m0p0_0\n');
        fprintf(fid1,'mnts sel=grp2,lmrd=m0p0_1\n');
        fprintf(fid1,'mnts sel=grp1,lmwr=s0_0\n');
    end
    
    fprintf(fid1,'//-------------- master config ---------------\n');
    fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
    fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
    fprintf(fid1,'setrl r10,#1    //SADDR\n');
    fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(0,2^16));
    fprintf(fid1,'setrh r14,#%d                \n',floor(0/2^16));
    fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
    fprintf(fid1,'ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
    fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
    fprintf(fid1,'setrl r10,#1   //SADDR\n');
    fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(0,2^16));
    fprintf(fid1,'setrh r14,#%d                \n',floor(0/2^16));
    fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
    %fprintf(fid1,'setrl r15,#%d                \n',(0+in_mask*2^4)*2^8);
    fprintf(fid1,'setrl r15,#%d                \n',0);
    fprintf(fid1,'setrh r17,#%d                \n',0);
    fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour5\n');
    
    fprintf(fid1,'//-------------- pe config ---------------\n');
    fprintf(fid1,'setrh r23, #30      // SHIFT \n');
    fprintf(fid1,'setrl r23, #0x0000  // DIV_EN\n');
    fprintf(fid1,'setrl r24, #0x2202  // MMAC0 \n');  
    fprintf(fid1,'setrl r25, #0x0000\n');
    fprintf(fid1,'setrh r25, #0x0000\n');
    fprintf(fid1,'setrl r26, #0xc022\n');
    fprintf(fid1,'setrh r26, #0x0023\n');
    
    fprintf(fid1,'dprc  mmac0=1\n');
    fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3\n');
    fprintf(fid1,'//--------------slave config--------------\n');
    fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',cfg_size);
    fprintf(fid1,'setrh r18,#0      //W[31:16]\n');
    fprintf(fid1,'setrl r19,#1      //H[15: 0]\n');
    fprintf(fid1,'setrh r19,#0      //H[31:16]\n');
    fprintf(fid1,'setrl r20,#1      //C[15: 0]\n');
    fprintf(fid1,'setrh r20,#0      //C[31:16]\n');
    fprintf(fid1,'setrl r21,#0      //local memory base address\n');
    fprintf(fid1,'setrh r21,#0      //div en\n');
    fprintf(fid1,'dstm0 slave0,mode=normal,precision=2\n');
    fprintf(fid1,'dstm0 slave0,inband=64bit,outband=64bit\n');
    fprintf(fid1,'//------------------------------------------------\n');
    fprintf(fid1,'init start-master0\n');
    fprintf(fid1,'wait slave0\n');
end
%%%%%%%%%%end%%%%%%%%%%
fprintf(fid1,'//step4 -----------------------------------------\n');
fprintf(fid1,'//memory -----------------------------------------\n');
if mod(n,2)==1
    fprintf(fid1,'memc  mode=1,access=1,grp3=1\n');%grp0 B_d grp1:x0 grp2:y grp3:x1
    fprintf(fid1,'//-------------- connect -----------------\n');
    fprintf(fid1,'mnts sel=grp3,lmrd=m0p0_0\n');
    fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0,p0-lmdat0=grp3\n');
else
    fprintf(fid1,'memc  mode=1,access=1,grp1=1\n');%grp0 B_d grp1:x0 grp2:y grp3:x1
    fprintf(fid1,'//-------------- connect -----------------\n');
    fprintf(fid1,'mnts sel=grp1,lmrd=m0p0_0\n');
    fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0,p0-lmdat0=grp1\n');
end
fprintf(fid1,'mnts sel=p-rd0,rd=iord0\n');
fprintf(fid1,'mnts sel=io-rd0,inside=3,outside=prd0\n');
fprintf(fid1,'mnts sel=p-rd1,rd=iord1\n');
fprintf(fid1,'mnts sel=io-rd1,inside=m0p1,outside=prd1\n');
fprintf(fid1,'mnts sel=mas0-2,p1-iodat=iord1\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=io-wr,din=pe\n');
fprintf(fid1,'mnts sel=p-wr,wr=iowr\n');

fprintf(fid1,'//-------------- master config ---------------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',0);
%fprintf(fid1,'setrl r9, #%d   //T\n',0);
%fprintf(fid1,'setrh r8, #%d   //S\n',r8_value_low);
%fprintf(fid1,'setrh r9, #%d   //T\n',r9_value_low);
fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r14,#%d   //LM-BASEADDR\n',mod(0,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(0/2^16));
fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
fprintf(fid1,'ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
%fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r10,#8   //SADDR\n');
fprintf(fid1,'setrl r14,#%d   //P1-BASEADDR\n',mod(i_addr_p1,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr_p1/2^16));
fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr_p0,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr_p0/2^16));
%fprintf(fid1,'setrl r15,#%d                \n',(0+in_mask*2^4)*2^8);
fprintf(fid1,'setrl r17,#%d                \n',0);
fprintf(fid1,'setrh r17,#%d                \n',signdet*2^11+1*2^12);
fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour6\n');

fprintf(fid1,'//-------------- pe config ---------------\n');
%fprintf(fid1,'setrl r8,  #29      // SHIFT_DELT \n');
%fprintf(fid1,'setrh r23, #%d      // SHIFT \n',com_shift);
fprintf(fid1,'setrl r8,  #%d      // SHIFT_DELT \n', 29 + com_shift);
fprintf(fid1,'setrh r23, #%d      // SHIFT \n',0);
fprintf(fid1,'setrl r23, #0xa088  // PER CH\n');
fprintf(fid1,'setrl r24, #0x2202  // MMAC0 \n');  
fprintf(fid1,'setrl r25, #0x0000\n');
fprintf(fid1,'setrh r25, #0x0000\n');
fprintf(fid1,'setrl r26, #0xc022\n');
fprintf(fid1,'setrh r26, #0x0023\n');
fprintf(fid1,'dprc  mmac0=1\n');
fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid1,'setrl r18,#%d   //channel length low  16bit\n',mod(ou_num,2^16));
fprintf(fid1,'setrh r18,#%d   //channel length high 16bit\n',floor(ou_num/2^16));
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
fprintf(fid1,'iow bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'wait interrupt\n');
fclose(fid1);

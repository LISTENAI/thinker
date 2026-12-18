%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_addr     = 0x20080000 + 0x00000 - 0x20050000;
i_num      = 16;
o_addr     = 0x20080000 + 32*1024 - 0x20050000 ;
length     = i_num;

act_type   = 'relux'; %{'relu','prelu','relux'};
id         = 2  ;

i_precision= 8  ;
o_precision= 8  ;%if relux, 8bit output only

relu_shift =  2  ;
prelu_shift=  28  ;
relu_x     =  6*2^4  ;

src_sel    =  0  ;%0:source in sharememory
                  %1:source in flash
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
in_num = ceil(length * i_precision /64);
ou_num = length*o_precision/8;

if(i_precision==8)
    iow_bw=64*o_precision/i_precision/2;
else
    iow_bw=64*o_precision/i_precision;
end

if(strcmp(act_type,'relu') || strcmp(act_type,'relux'))
    cnn_shift_total = (relu_shift)+(63)*2^8+1*2^15;
elseif(strcmp(act_type,'prelu'))
    cnn_shift_total = (relu_shift)+(relu_shift+prelu_para)*2^8+1*2^15;
else
    cnn_shift_total = 0;
end

if(i_precision==8)
    intval=1;
else
    intval=0;
end

r8_value_low = mod(in_num,256)+mod(intval,256)*2^8;
r9_value_low = floor(in_num/256)+floor(intval/256)*2^8;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fid1= fopen('test.s','w');
fprintf(fid1,'//-------------- connect -----------------\n');

if(src_sel==0)
	fprintf(fid1,'mnts sel=p-rd0,rd=iord0 \n');
	fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0 \n');
	fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0 \n');
else
	fprintf(fid1,'mnts sel=io-ahb,rd=m0p0\n');
	fprintf(fid1,'mnts sel=mas0-1,p0-iodat=ioahb\n');
end

fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h \n');
fprintf(fid1,'mnts sel=io-wr,din=pe \n');
fprintf(fid1,'mnts sel=p-wr,wr=iowr \n');

switch (i_precision)
    case 8
        fprintf(fid1,'setrl r8, #0x0101           \n');
        fprintf(fid1,'setrh r8, #0x0101           \n');
    case 16
        fprintf(fid1,'setrl r8, #0x0001           \n');
        fprintf(fid1,'setrh r8, #0x0001           \n');
    case 32
        fprintf(fid1,'setrl r8, #0x0001           \n');
        fprintf(fid1,'setrh r8, #0x0000           \n');
end

fprintf(fid1,'mnts sel=mas0-2,p1-iodat=r8 \n');
fprintf(fid1,'//-------------- master config ---------------\n');
fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
fprintf(fid1,'setrl r10,#8    //SADDR\n');
fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr/2^16));
fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
fprintf(fid1,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setrh r23, #0x%x    // SHIFT \n',cnn_shift_total);
if(strcmp(act_type,'relux'))
    fprintf(fid1,'setrl r23, #0x0800    //RELUX\n');
    fprintf(fid1,'setrl r8, #%d           \n',mod(relu_x,2^16));
    fprintf(fid1,'setrh r8, #%d           \n',floor(relu_x/2^16));
else
    fprintf(fid1,'setrl r23, #0                \n');
end
switch(i_precision)
   case 8
       fprintf(fid1,'setrl r24, #0x7700  // MMAC0\n');
       fprintf(fid1,'setrl r25, #0x0000\n');
       fprintf(fid1,'setrl r26, #0x4044\n');
       fprintf(fid1,'setrh r26, #0x04%x2\n',log2(o_precision)-3);
       fprintf(fid1,'dprc  mmac0=1\n');
       fprintf(fid1,'dprc  comshift=l4,outlayer=l6,outlayer-mode=%d,layer3-mode=3,intgnet=l3,intgnet-mode=1\n',6-log2(o_precision));
   %case 16
   %    fprintf(fid1,'setrl r24, #0x1101  // MMAC0\n');
   %    fprintf(fid1,'setrl r25, #0x0000\n');
   %    fprintf(fid1,'setrl r26, #0x4033\n');
   %    fprintf(fid1,'setrh r26, #0x00%x2\n',log2(o_precision)-3);
   %    fprintf(fid1,'dprc  mmac0=1\n');
   %    fprintf(fid1,'dprc  comshift=l2,outlayer=l6,outlayer-mode=%d\n',5-log2(o_precision));
   case 32
       fprintf(fid1,'setrl r24, #0x2202  // MMAC0\n');
       fprintf(fid1,'setrl r25, #0x0000\n');
       fprintf(fid1,'setrl r26, #0xc022\n');
       fprintf(fid1,'setrh r26, #0x00%x3\n',log2(o_precision)-3);
       fprintf(fid1,'dprc  mmac0=1\n');
       fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=%d,layer3-mode=1,addtree=l3\n',6-log2(o_precision));      
end
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'setrl r20,#0x%x   //address low  16bit\n',mod(o_addr,2^16));
fprintf(fid1,'setrh r20,#0x%x    //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid1,'setrl r18,#%d    //channel length low  16bit\n',mod(ou_num,2^16));
fprintf(fid1,'setrh r18,#%d    //channel length high 16bit\n',floor(ou_num/2^16));
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
fprintf(fid1,'iow bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow          \n');
fprintf(fid1,'wait interrupt    \n');

fclose(fid1);
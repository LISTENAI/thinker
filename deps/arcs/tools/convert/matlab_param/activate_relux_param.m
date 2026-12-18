function activate_relux_param(filename, funcname)

i_addr     = 0  ;
i_num      = 17 ;

o_addr     = 0  ;

act_type   = {'relu','prelu','relux'};
id         = 2               ;

i_precision= 8  ;
o_precision= 8  ; ;%if relux, 8bit output only

relu_shift =  2  ;
prelu_shift=  3  ;
relu_x     =  6*2^4  ;

in_num = ceil(i_num * i_precision /64);
ou_num = i_num*o_precision/8;

if(i_precision==8)
    iow_bw=64*o_precision/i_precision/2;
else
    iow_bw=64*o_precision/i_precision;
end

if(strcmp(act_type,'relu'))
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



fid1 = fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
%{r0-r5} => {src,dst,size,pos_shift,neg_shift,(outbits<<8)|in_bits}
fprintf(fid1,'ldm r0, {r0-r5}\n');
fprintf(fid1,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router  \n');

fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=p-rd0,rd=iord0 \n');
fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0 \n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0 \n');

fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h \n');
fprintf(fid1,'mnts sel=io-wr,din=pe \n');
fprintf(fid1,'mnts sel=p-wr,wr=iowr \n');

%switch (i_precision)
%    case 8
%        fprintf(fid1,'setrl r8, #0x0101           \n');
%        fprintf(fid1,'setrh r8, #0x0101           \n');
%    case 16
%        fprintf(fid1,'setrl r8, #0x0001           \n');
%        fprintf(fid1,'setrh r8, #0x0001           \n');
%    case 32
%        fprintf(fid1,'setrl r8, #0x0001           \n');
%        fprintf(fid1,'setrh r8, #0x0000           \n');
%end
%<<<==================================
fprintf(fid1,'mov r7, r5  \n' ) ;
fprintf(fid1,'and r7, #0xff // i_precision \n' );

fprintf(fid1,'cmp r7, #8 \n' );
fprintf(fid1,'beq  __%s_mnts_8bit \n' ,(funcname));
fprintf(fid1,'cmp r7, #16 \n' );
fprintf(fid1,'beq  __%s_mnts_16bit \n' ,(funcname));
fprintf(fid1,'cmp r7, #32 \n' );
fprintf(fid1,'beq  __%s_mnts_32bit \n' ,(funcname));

fprintf(fid1,'__%s_mnts_8bit: \n' ,(funcname));
fprintf(fid1,'setrl r8, #0x0101           \n' );
fprintf(fid1,'setrh r8, #0x0101           \n' );
fprintf(fid1,'b  __%s_mnts_exit \n' ,(funcname));

fprintf(fid1,'__%s_mnts_16bit: \n' ,(funcname));
fprintf(fid1,'setrl r8, #0x0001           \n' );
fprintf(fid1,'setrh r8, #0x0001           \n' );
fprintf(fid1,'b  __%s_mnts_exit \n' ,(funcname));

fprintf(fid1,'__%s_mnts_32bit: \n' ,(funcname));
fprintf(fid1,'setrl r8, #0x0001           \n' );
fprintf(fid1,'setrh r8, #0x0000           \n' );
fprintf(fid1,'__%s_mnts_exit: \n' ,(funcname));
%==================================>>> 

fprintf(fid1,'mnts sel=mas0-2,p1-iodat=r8 \n');
fprintf(fid1,'//-------------- master config ---------------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
%fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);

%<<<================================== 
%"""
%in_num = np.ceil(length * i_precision / 64)
%if (i_precision == 8):
%    intval = 1
%else:
%    intval = 0
%r8_value_low = np.mod(in_num,256) + np.mod(intval,256) * 2 ** 8
%r9_value_low = int(np.floor(in_num / 256)) + int(np.floor(intval / 256)) * 2 ** 8
%""" 
fprintf(fid1,'mov r7, r2 // in_num \n' );
fprintf(fid1,'mov r6, r5 \n' );
fprintf(fid1,'and r6, #0xff \n' );
fprintf(fid1,'mul r7, r6 \n' ) ; 
fprintf(fid1,'add r7, #63 \n' );
fprintf(fid1,'lsr r7, #6 \n' );

fprintf(fid1,'mov r6, r5  // intval \n' ) ; %TODO
fprintf(fid1,'and r6, #0xff \n' );
fprintf(fid1,'and r6, #8 \n' );
fprintf(fid1,'lsr r6, #3 \n' );  %1/0

fprintf(fid1,'mov r10, r6 // r8_value_low \n' );
fprintf(fid1,'and r10, #0xff \n' );
fprintf(fid1,'lsl r10, #8   // H intval \n' );
fprintf(fid1,'mov r8, r7 // in_num \n' );
fprintf(fid1,'and r8, #0xff // L in_num \n' );
fprintf(fid1,'orr r8, r10 \n' );

fprintf(fid1,'mov r10, r6 // r9_value_low \n' );
fprintf(fid1,'lsr r10, #8 \n' );
fprintf(fid1,'lsl r10, #8 // H intval \n' );
fprintf(fid1,'mov r9, r7  \n' );
fprintf(fid1,'lsr r9, #8  // L in_num \n' );
fprintf(fid1,'orr r9, r10 \n' );
%#==================================>>>   

fprintf(fid1,'setrl r10,#8    //SADDR\n');
%fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
%fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr/2^16));
%#<<<==================================
fprintf(fid1,'mov r14,r0 \n');
%#==================================>>>  

%fprintf(fid1,'ares mode=master,sel=select0,chs=2,crs=0,cmc=2,ces=4\n');
fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
%fprintf(fid1,'ares mode=master,sel=select1,hes=1,elc=0,efos=0,els=0,elf=0,efcs=2\n');
fprintf(fid1,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
%fprintf(fid1,'ares mode=master,sel=select2,aps=0,hlcs=0,mos=0,eac=0,cas=1\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%fprintf(fid1,'ares mode=master,sel=select2,aps=1,hlcs=0,mos=0,eac=0,cas=1\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%fprintf(fid1,'ares mode=master,sel=select3,dsc=4\n');
fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
%fprintf(fid1,'setrh r23, #0x%x    // SHIFT \n',cnn_shift_total);
%fprintf(fid1,'setrl r23, #0                \n');

%#<<<================================== 
fprintf(fid1, 'mov r23, r3\n');
fprintf(fid1, 'mov r8, r4\n');
%#==================================>>> 

%switch(i_precision)
%   case 8
%       fprintf(fid1,'setrl r24, #0x7700  // MMAC0\n');
%       fprintf(fid1,'setrl r25, #0x0000\n');
%       fprintf(fid1,'setrl r26, #0x4044\n');
%       fprintf(fid1,'setrh r26, #0x04%x2\n',log2(o_precision)-3);
%       fprintf(fid1,'dprc  mmac0=1\n');
%       fprintf(fid1,'dprc  comshift=l4,outlayer=l6,outlayer-mode=%d,layer3-mode=3,intgnet=l3,intgnet-mode=1\n',6-log2(o_precision));
%   case 16
%       fprintf(fid1,'setrl r24, #0x1101  // MMAC0\n');
%       fprintf(fid1,'setrl r25, #0x0000\n');
%       fprintf(fid1,'setrl r26, #0x4033\n');
%       fprintf(fid1,'setrh r26, #0x00%x2\n',log2(o_precision)-3);
%       fprintf(fid1,'dprc  mmac0=1\n');
%       fprintf(fid1,'dprc  comshift=l2,outlayer=l6,outlayer-mode=%d\n',5-log2(o_precision));
%   case 32
%       fprintf(fid1,'setrl r24, #0x2202  // MMAC0\n');
%       fprintf(fid1,'setrl r25, #0x0000\n');
%       fprintf(fid1,'setrl r26, #0xc022\n');
%       fprintf(fid1,'setrh r26, #0x00%x3\n',log2(o_precision)-3);
%       fprintf(fid1,'dprc  mmac0=1\n');
%       fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=%d,layer3-mode=1,addtree=l3\n',6-log2(o_precision));
%       
%end

fprintf(fid1,'cmp r5, #0x%02x%02x \n' , 8, 8);
fprintf(fid1,'beq __%s_master_i8_o8 \n' , funcname);
fprintf(fid1,'cmp r5, #0x%02x%02x \n' , 32, 8);
fprintf(fid1,'beq __%s_master_i8_o32 \n' , funcname);
fprintf(fid1,'cmp r5, #0x%02x%02x \n' , 8, 32);
fprintf(fid1,'beq __%s_master_i32_o8 \n' , funcname);
fprintf(fid1,'cmp r5, #0x%02x%02x \n' , 32, 32);
fprintf(fid1,'beq __%s_master_i32_o32 \n' , funcname);

fprintf(fid1,'__%s_master_i8_o8: \n' , funcname);
fprintf(fid1,'setrl r24, #0x7700  // MMAC0\n' );
fprintf(fid1,'setrl r25, #0x0000\n' );
fprintf(fid1,'setrl r26, #0x4044\n' );
fprintf(fid1,'setrh r26, #0x04%x2\n' , (log2(8)) - 3);
fprintf(fid1,'dprc  mmac0=1\n' );
fprintf(fid1,'dprc  comshift=l4,outlayer=l6,outlayer-mode=%d,layer3-mode=3,intgnet=l3,intgnet-mode=1\n' , 6 - (log2(8)));
fprintf(fid1,'b __%s_master_exit \n' , funcname);

fprintf(fid1,'__%s_master_i8_o32: \n' , funcname);
fprintf(fid1,'setrl r24, #0x7700  // MMAC0\n' );
fprintf(fid1,'setrl r25, #0x0000\n' );
fprintf(fid1,'setrl r26, #0x4044\n' );
fprintf(fid1,'setrh r26, #0x04%x2\n' , (log2(32)) - 3);
fprintf(fid1,'dprc  mmac0=1\n' );
fprintf(fid1,'dprc  comshift=l4,outlayer=l6,outlayer-mode=%d,layer3-mode=3,intgnet=l3,intgnet-mode=1\n' , 6 - (log2(32)));
fprintf(fid1,'b __%s_master_exit \n' , funcname);

fprintf(fid1,'__%s_master_i32_o8: \n' , funcname);
fprintf(fid1,'setrl r24, #0x2202  // MMAC0\n' );
fprintf(fid1,'setrl r25, #0x0000\n' );
fprintf(fid1,'setrl r26, #0xc022\n' );
fprintf(fid1,'setrh r26, #0x00%x3\n' , (log2(8)) - 3);
fprintf(fid1,'dprc  mmac0=1\n' );
fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=%d,layer3-mode=1,addtree=l3\n' , 6 - (log2(8)));
fprintf(fid1,'b __%s_master_exit \n' , funcname);

fprintf(fid1,'__%s_master_i32_o32: \n' , funcname);
fprintf(fid1,'setrl r24, #0x2202  // MMAC0\n' );
fprintf(fid1,'setrl r25, #0x0000\n' );
fprintf(fid1,'setrl r26, #0xc022\n' );
fprintf(fid1,'setrh r26, #0x00%x3\n' , (log2(32)) - 3);
fprintf(fid1,'dprc  mmac0=1\n' );
fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=%d,layer3-mode=1,addtree=l3\n' , 6 - (log2(32)));
fprintf(fid1,'__%s_master_exit: \n' , funcname);

fprintf(fid1,'//-------------- iowr config -----------------\n');
%fprintf(fid1,'setrl r20,#0x%x   //address low  16bit\n',mod(o_addr,2^16));
%fprintf(fid1,'setrh r20,#0x%x    //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid1,'mov r20,r1 \n' );

%fprintf(fid1,'setrl r18,#%d    //channel length low  16bit\n',mod(ou_num,2^16));
%fprintf(fid1,'setrh r18,#%d    //channel length high 16bit\n',floor(ou_num/2^16));

fprintf(fid1,'mov r6, r5 \n' );
fprintf(fid1,'lsr r6, #8 \n' );  % o_precision
fprintf(fid1,'mov r18, r2 \n' );
fprintf(fid1,'mul r18, r6 \n' );
fprintf(fid1,'lsr r18, #3 \n' );

fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
%fprintf(fid1,'iow bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);

%"""
%if (i_precision == 8):
%    iow_bw = 64 * o_precision / i_precision / 2
%else:
%    iow_bw = 64 * o_precision / i_precision
%"""
fprintf(fid1,'cmp r5, #0x%02x%02x \n' , 8, 8);
fprintf(fid1,'beq __%s_iow_i8_o8 \n' , funcname);
fprintf(fid1,'cmp r5, #0x%02x%02x \n' , 32, 8);
fprintf(fid1,'beq __%s_iow_i8_o32 \n' , funcname);
fprintf(fid1,'cmp r5, #0x%02x%02x \n' , 8, 32);
fprintf(fid1,'beq __%s_iow_i32_o8 \n' , funcname);
fprintf(fid1,'cmp r5, #0x%02x%02x \n' , 32, 32);
fprintf(fid1,'beq __%s_iow_i32_o32 \n' , funcname);

fprintf(fid1,'__%s_iow_i8_o8: \n' , funcname);
fprintf(fid1,'iow bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n' , 64 * 8 / 8 / 2);
fprintf(fid1,'b __%s_iow_exit \n' , funcname);

fprintf(fid1,'__%s_iow_i8_o32: \n' , funcname);
fprintf(fid1,'iow bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n' , 64 * 32 / 8 / 2);
fprintf(fid1,'b __%s_iow_exit \n' , funcname);

fprintf(fid1,'__%s_iow_i32_o8: \n' , funcname);
fprintf(fid1,'iow bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n' , 64 * 8 / 32);
fprintf(fid1,'b __%s_iow_exit \n' , funcname);

fprintf(fid1,'__%s_iow_i32_o32: \n' , funcname);
fprintf(fid1,'iow bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n' , 64 * 32 / 32 );
fprintf(fid1,'__%s_iow_exit: \n' , funcname);


fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow          \n');
%fprintf(fid1,'wait interrupt    \n');

fprintf(fid1,'mov  r0, #0\n');
fprintf(fid1,'bl   lr\n');

fclose(fid1);
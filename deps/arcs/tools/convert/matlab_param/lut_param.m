%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
function lut_param(filename, funcname)

i_addr   = 21     ;
cfg_size = 39     ;%point number(=2*Byte)

o_addr   = 0      ;

act_type = 0      ;% 0:sigmoid  1:tanh
src_sel     = 0		;% 0:sharememory 1:flash
%i_precision   = 32 ;
%o_precision   = 32 ;
in_num = ceil(cfg_size * 32 /64);
r8_value_low = mod(in_num,256);
r9_value_low = floor(in_num/256);



fid1 = fopen(filename,'w');
fprintf(fid1,'%s:\n' , (funcname));
%{r0-r4} = {src,dst,size,type,(outbits<<8)|inbits}
fprintf(fid1,'ldm r0, {r0-r5}\n' );
fprintf(fid1,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router  \n');

fprintf(fid1,'//-------------- connect -----------------\n');
%if(src_sel==0)
%	fprintf(fid1,'mnts sel=p-rd0,rd=iord0 \n');
%	fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0 \n');
%	fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0 \n');
%else
%	fprintf(fid1,'mnts sel=io-ahb,rd=m0p0\n');
%	fprintf(fid1,'mnts sel=mas0-1,p0-iodat=ioahb\n');
%end
fprintf(fid1, 'cmp r5,#0\n');
fprintf(fid1, 'beq __lut_src_sel_1\n');
fprintf(fid1, 'b __lut_src_sel_0\n');

fprintf(fid1, '__lut_src_sel_1:\n');
fprintf(fid1,'mnts sel=p-rd0,rd=iord0 \n');
fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0 \n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0 \n');
fprintf(fid1, 'b __lut_src_sel_exit\n');
fprintf(fid1, '__lut_src_sel_0:\n');
fprintf(fid1,'mnts sel=io-ahb,rd=m0p0\n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=ioahb\n');
fprintf(fid1, 'b __lut_src_sel_exit\n');
fprintf(fid1, '__lut_src_sel_exit:\n');

%if(act_type==0)
%	fprintf(fid1,'mnts sel=sigmoid,din=m0l\n');
%    fprintf(fid1,'mnts sel=pe,row=sigmoid,col=sigmoid\n');
%else
%	fprintf(fid1,'mnts sel=tanh,din=m0l\n');
%    fprintf(fid1,'mnts sel=pe,row=tanh,col=tanh\n');
%end

fprintf(fid1,'mov r7, r3\n'); % type
fprintf(fid1,'cmp r7, #0 \n' );
fprintf(fid1,'beq __%s_mnts_sigmoid \n' , (funcname));
fprintf(fid1,'cmp r7, #1 \n' )
fprintf(fid1,'beq __%s_mnts_tanh \n' , (funcname));

fprintf(fid1,'__%s_mnts_sigmoid:\n' , (funcname));
fprintf(fid1,'mnts sel=sigmoid,din=m0l\n' );
fprintf(fid1,'mnts sel=pe,row=sigmoid,col=sigmoid\n' );
fprintf(fid1,'b __%s_mnts_exit\n',(funcname));

fprintf(fid1,'__%s_mnts_tanh:\n' , (funcname));
fprintf(fid1,'mnts sel=tanh,din=m0l\n' );
fprintf(fid1,'mnts sel=pe,row=tanh,col=tanh\n' );
# #fprintf(fid1,'b __%s_mnts_exit\n',(funcname));
fprintf(fid1,'__%s_mnts_exit:\n' , (funcname));

fprintf(fid1,'mnts sel=io-wr,din=pe\n');
fprintf(fid1,'mnts sel=p-wr,wr=iowr  \n');
fprintf(fid1,'//-------------- master config ---------------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
%fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);

fprintf(fid1,'mov r7, r2\n'); % in_num = np.ceil(cfg_size * 32 / 64)
fprintf(fid1,'lsl r7, #5\n');
fprintf(fid1,'add r7, #63\n');
fprintf(fid1,'lsr r7, #6\n');
fprintf(fid1,'mov r6, r7\n'); % r8(l)
fprintf(fid1,'and r6, #0xff\n');
fprintf(fid1,'movl r8, r6\n');
fprintf(fid1,'mov r6, r7\n'); % r9(l)
fprintf(fid1,'lsr r6, #8\n');
fprintf(fid1,'movl r9, r6\n');

fprintf(fid1,'setrl r10,#8    //SADDR\n');
%fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
%fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr/2^16));

fprintf(fid1,'mov r14, r0\n');

fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
fprintf(fid1,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour1\n');


fprintf(fid1,'mov r7,r4\n');
fprintf(fid1,'lsr r7,#8\n');
fprintf(fid1,'cmp r7,#8\n');
fprintf(fid1,'beq __%s_pe_iow_o8\n', (funcname));
fprintf(fid1,'cmp r7,#32\n');
fprintf(fid1,'beq __%s_pe_iow_o32\n', (funcname));

fprintf(fid1,'__%s_pe_iow_o8:\n' , (funcname));
%=o_precision=8bit
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setrh r23, #24        // shift\n');
fprintf(fid1,'setrl r24, #0x2212   // MMAC\n');
fprintf(fid1,'setrl r26, #0xc022\n');
fprintf(fid1,'setrh r26, #0x0103\n');
fprintf(fid1,'dprc  mmac0=1\n');
fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=3,layer3-mode=1,addtree=l3\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
%fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
%fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));

fprintf(fid1,'mov r20, r1\n');

%fprintf(fid1,'setrl r18,#%d   //channel length low  16bit\n',mod(cfg_size,2^16));
%fprintf(fid1,'setrh r18,#%d   //channel length high 16bit\n',floor(cfg_size/2^16));

fprintf(fid1,'mov r7, r2\n');
fprintf(fid1,'mov r18, r7\n');

fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
fprintf(fid1,'iow bw=16bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'b __%s_pe_iow_exit\n', (funcname));

fprintf(fid1,'__%s_pe_iow_o32:\n' , (funcname));
%o_precision=32bit
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setrh r23, #0        // shift\n');
fprintf(fid1,'setrl r24, #0x2212   // MMAC\n');
fprintf(fid1,'setrl r26, #0xc022\n');
fprintf(fid1,'setrh r26, #0x0123\n');
fprintf(fid1,'dprc  mmac0=1\n');
fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
%fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
%fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));

fprintf(fid1,'mov r20, r1\n');

%fprintf(fid1,'setrl r18,#%d   //channel length low  16bit\n',mod(cfg_size*4,2^16));
%fprintf(fid1,'setrh r18,#%d   //channel length high 16bit\n',floor(cfg_size*4/2^16));

fprintf(fid1,'mov r7, r2\n');
fprintf(fid1,'lsl r7, #2\n');
fprintf(fid1,'mov r18, r7\n');

fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
fprintf(fid1,'iow bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'b __%s_pe_iow_exit\n', (funcname));

fprintf(fid1,'__%s_pe_iow_exit:\n' , (funcname));

fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow          \n');
%fprintf(fid1,'wait interrupt    \n');

fprintf(fid1,'mov  r0, #0\n' );
fprintf(fid1,'bl   lr\n' );

fclose(fid1);
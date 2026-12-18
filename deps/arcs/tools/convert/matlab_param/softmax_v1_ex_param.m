function[] = softmax_v1_ex_param(filename, funcname)

% process�
% max->sharememory(o_addr)
% vec_offset->localmemory
% vec_exp->sharememory(i_addr)  => o_addr
% vec_sum->sharememory(o_addr)  => o_addr error
% div->sharememory(r8)
% vec_scale->sharremeory(o_addr)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%input    1bit-sign     7bit-inte     25bit-frac
%output   1bit-sign     16bit-inte    15bit-frac
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
%i_addr      = 0x00000   	;   % [13421772, 3355443]
%i_num       = 2 	;

%o_addr      = 0x8000   	; % [ 18823, 13944]

src_sel     = 0		;% 0:sharememory 1:flash
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%length = i_num;
%in_num = ceil(length*32/64);
%in_num_offs = mod(length*32,64)/32;

%in_mask = mod(length*32,64)/8;

%r8_value_low = mod(in_num,256);
%r9_value_low = floor(in_num/256);

%ou_num = length*4;


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fid1= fopen(filename,'w');
fprintf(fid1, '%s:\n', funcname);
fprintf(fid1, 'mov r4,r0\n');
fprintf(fid1, 'mov r5,r4\n');
fprintf(fid1, 'add r5, #36\n')

%%%%%%%%%%%%%%%%%%
%%%%% maxmin %%%%%
%%%%%%%%%%%%%%%%%%
fprintf(fid1,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1,'//-------------- connect -----------------\n');
%if(src_sel==0)
%	fprintf(fid1,'mnts sel=p-rd0,rd=iord0 \n');
%	fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0 \n');
%	fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0 \n');
%else
%	fprintf(fid1,'mnts sel=io-ahb,rd=m0p0\n');
%	fprintf(fid1,'mnts sel=mas0-1,p0-iodat=ioahb\n');
%end
fprintf(fid1, 'ldro r7, r4, #60 //src_sel\n');
fprintf(fid1, 'cmp r7,#0\n');
fprintf(fid1, 'beq __maxmin_src_sel_1\n');
fprintf(fid1, 'b __maxmin_src_sel_0\n');

fprintf(fid1, '__maxmin_src_sel_1:\n');
fprintf(fid1,'mnts sel=p-rd0,rd=iord0 \n');
fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0 \n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0 \n');
fprintf(fid1, 'b __maxmin_src_sel_exit\n');
fprintf(fid1, '__maxmin_src_sel_0:\n');
fprintf(fid1,'mnts sel=io-ahb,rd=m0p0\n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=ioahb\n');
fprintf(fid1, 'b __maxmin_src_sel_exit\n');
fprintf(fid1, '__maxmin_src_sel_exit:\n');


fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=io-wr,din=pe\n');
fprintf(fid1,'mnts sel=p-wr,wr=iowr\n');

fprintf(fid1,'//-------------- master config ---------------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
%fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
fprintf(fid1,'ldro r7, r4, #24\n');
fprintf(fid1,'movl r8, r7\n');
fprintf(fid1,'ldro r7, r4, #28\n');
fprintf(fid1,'movl r9, r7\n');

fprintf(fid1,'setrl r10,#8    //SADDR\n');
%fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
%fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr/2^16));
fprintf(fid1,'ldro r14,r4,#0\n');

fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
fprintf(fid1,'ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r8,  #0x0000   //S\n');
fprintf(fid1,'setrh r8,  #0x8000   //S\n');

%fprintf(fid1,'setrl r15,#0x%x000  \n',8+in_mask);
fprintf(fid1,'ldro r7,r4,#20\n');
fprintf(fid1,'add r7,#8\n');
fprintf(fid1,'lsl r7,#12\n');
fprintf(fid1,'movl r15,r7\n');

fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setrh r23, #0x0    // SHIFT \n');
fprintf(fid1,'setrl r23, #0               \n');
fprintf(fid1,'setrl r24, #0x3343  // MMAC0 \n');
fprintf(fid1,'setrh r24, #0x0003        \n');
%fprintf(fid1,'setrl r26, #0x%x%x22         \n',(4+2+floor(in_num_offs/4)),(mod(in_num_offs,4))*4);
%fprintf(fid1,'setrh r26, #0x0002         \n');
fprintf(fid1,'ldro r26,r5,#0\n');
%fprintf(fid1,'mov   r27, #0x%x             \n',in_num-1);
fprintf(fid1,'ldro r27,r5,#4\n');
fprintf(fid1,'dprc  mmac0=1                \n');
fprintf(fid1,'dprc  layer3-mode=3,intgnet=l3,intgnet-mode=5,outlayer=l4\n');

fprintf(fid1,'//-------------- iowr config -----------------\n');
%fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
%fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid1,'ldro r20,r4,#4\n');
fprintf(fid1,'setrl r18,#%d   //channel length low  16bit\n',8);
fprintf(fid1,'setrh r18,#%d   //channel length high 16bit\n',0);
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
fprintf(fid1,'iow bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow\n');



%%%%%%%%%%%%%%%%%%
%%%%% offset %%%%%
%%%%%%%%%%%%%%%%%%
fprintf(fid1,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1,'//------------- memory config ------------\n');
fprintf(fid1,'memc  mode=1,access=1,grp0=1,grp1=1,grp2=1,grp3=1,grp4=1,grp5=1\n');
fprintf(fid1,'//-------------- connect -----------------\n');
%if (src_sel==1)
%    fprintf(fid1,'mnts sel=io-ahb,rd=m0p0\n');
%    fprintf(fid1,'mnts sel=mas0-1,p0-iodat=ioahb\n');
%else
%    fprintf(fid1,'mnts sel=p-rd0,rd=iord0\n');
%    fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0\n');
%    fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0\n');
%end
fprintf(fid1, 'ldro r7, r4, #60 //src_sel\n');
fprintf(fid1, 'cmp r7,#1\n');
fprintf(fid1, 'beq __offset_src_sel_1\n');
fprintf(fid1, 'b __offset_src_sel_0\n');

fprintf(fid1, '__offset_src_sel_1:\n');
fprintf(fid1,'mnts sel=io-ahb,rd=m0p0\n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=ioahb\n');
fprintf(fid1, 'b __offset_src_sel_exit\n');
fprintf(fid1, '__offset_src_sel_0:\n');
fprintf(fid1,'mnts sel=p-rd0,rd=iord0\n');
fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0\n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0\n');
fprintf(fid1, 'b __offset_src_sel_exit\n');
fprintf(fid1, '__offset_src_sel_exit:\n');

fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=slv0,din=pe,mode=1\n');
fprintf(fid1,'mnts sel=grp4,lmwr=s0_0\n');
fprintf(fid1,'mnts sel=grp5,lmwr=s0_1\n');
%fprintf(fid1,'mov   r8, #%d          \n',o_addr);
fprintf(fid1,'ldro r8,r4,#4\n');

fprintf(fid1,'addm  r8, #0x2005\n');
fprintf(fid1,'ldr   r8, [r8]           \n');
fprintf(fid1,'mnts sel=mas0-2,p1-iodat=r8  \n');
fprintf(fid1,'//-------------- master config ---------------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
%fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
fprintf(fid1,'ldro r7, r4, #24\n');
fprintf(fid1,'movl r8, r7\n');
fprintf(fid1,'ldro r7, r4, #28\n');
fprintf(fid1,'movl r9, r7\n');

fprintf(fid1,'setrl r10,#8    //SADDR\n');
%fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
%fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr/2^16));
fprintf(fid1,'ldro r14,r4,#0\n');

fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
fprintf(fid1,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'setrl r15,#18\n');
fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setrh r23, #0       // SHIFT\n');
fprintf(fid1,'setrl r23, #0       \n');
fprintf(fid1,'setrl r24, #0x2202  // MMAC0\n');
fprintf(fid1,'setrl r25, #0x0000\n');
fprintf(fid1,'setrh r25, #0x0000\n');
fprintf(fid1,'setrl r26, #0xc122\n');
fprintf(fid1,'setrh r26, #0x0123\n');
fprintf(fid1,'setrl r8 , #0x0001  // scale value\n');
fprintf(fid1,'setrh r8 , #0x0000  // scale value\n');
fprintf(fid1,'setrl r9 , #0xFFFF  // scale value\n');
fprintf(fid1,'setrh r9 , #0xFFFF  // scale value\n');
fprintf(fid1,'mov   r10,r8\n');
fprintf(fid1,'mov   r11,r9\n');
fprintf(fid1,'dprc  mmac0=1\n');
fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3\n');
fprintf(fid1,'//slave ------------------------------------------\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',length);
%fprintf(fid1,'setrh r18,#0      //W[31:16]\n');
fprintf(fid1,'ldro r18,r4,#8\n');

fprintf(fid1,'setrl r19,#1      //H[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //H[31:16]\n');
fprintf(fid1,'setrl r20,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r20,#0      //C[31:16]\n');
fprintf(fid1,'setrl r21,#0      //local memory base address\n');
fprintf(fid1,'setrh r21,#0      //pool stride\n');
fprintf(fid1,'dstm0 slave0,mode=normal,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=64bit,outband=64bit\n');
fprintf(fid1,'//------------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait slave0\n');



%%%%%%%%%%%%%%%%%%
%%%%%%% exp %%%%%%
%%%%%%%%%%%%%%%%%%
fprintf(fid1,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1,'//================================================\n');
fprintf(fid1,'//loop calculation\n');
fprintf(fid1,'//================================================\n');
fprintf(fid1,'mov  r27,#5      \n'           );
fprintf(fid1,'movl r22,#0x1000 \n'           );
fprintf(fid1,'movh r22,#23     \n'           );

fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'__loop_vec_exp:\n'   );

fprintf(fid1,'mnts sel=mas0-0,mode0=1,mode1=1\n');
fprintf(fid1,'mnts sel=mas0-1,p0-lmdat0=grp4,p0-lmdat1=grp5\n');
fprintf(fid1,'mnts sel=grp4,lmrd=m0p0_0\n');
fprintf(fid1,'mnts sel=grp5,lmrd=m0p0_1\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');

fprintf(fid1,'cmp r27,#5\n');
fprintf(fid1,'beq __exp_1st_mnt\n');

fprintf(fid1,'cmp r27,#4\n');
fprintf(fid1,'beq __exp_2nd_4th_mnt\n');

fprintf(fid1,'cmp r27,#2\n');
fprintf(fid1,'beq __exp_2nd_4th_mnt\n');

fprintf(fid1,'mnts sel=mas0-2,p1-lmdat0=grp2,p1-lmdat1=grp3\n');
fprintf(fid1,'mnts sel=grp2,lmrd=m0p1_0\n');
fprintf(fid1,'mnts sel=grp3,lmrd=m0p1_1\n');

fprintf(fid1,'cmp r27,#1\n');
fprintf(fid1,'beq __exp_5th_mnt\n');

fprintf(fid1,'__exp_1st_mnt:\n');
fprintf(fid1,'mnts sel=slv0,din=pe,mode=1\n');
fprintf(fid1,'mnts sel=grp0,lmwr=s0_0\n');
fprintf(fid1,'mnts sel=grp1,lmwr=s0_1\n');
fprintf(fid1,'b __exp_cal\n');

fprintf(fid1,'__exp_2nd_4th_mnt:\n');
fprintf(fid1,'mnts sel=mas0-2,p1-lmdat0=grp0,p1-lmdat1=grp1\n');
fprintf(fid1,'mnts sel=grp0,lmrd=m0p1_0\n');
fprintf(fid1,'mnts sel=grp1,lmrd=m0p1_1\n');
fprintf(fid1,'mnts sel=slv0,din=pe,mode=1\n');
fprintf(fid1,'mnts sel=grp2,lmwr=s0_0\n');
fprintf(fid1,'mnts sel=grp3,lmwr=s0_1\n');
fprintf(fid1,'b __exp_cal\n');

fprintf(fid1,'__exp_5th_mnt:\n');
fprintf(fid1,'mnts sel=io-wr,din=pe\n');
fprintf(fid1,'mnts sel=p-wr,wr=iowr\n');

fprintf(fid1,'__exp_cal:\n');

fprintf(fid1,'//-------------- master config ---------------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
%fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
fprintf(fid1,'ldro r7, r4, #24\n');
fprintf(fid1,'movl r8, r7\n');
fprintf(fid1,'ldro r7, r4, #28\n');
fprintf(fid1,'movl r9, r7\n');

fprintf(fid1,'setrl r10,#1    //SADDR\n');
fprintf(fid1,'setrl r14,#0   //P0-BASEADDR\n');
fprintf(fid1,'setrh r14,#0                \n');
fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
fprintf(fid1,'ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour5\n');

fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'mov r23, r22         \n');
fprintf(fid1,'setrl r24, #0x2202  // MMAC0\n');
fprintf(fid1,'setrl r25, #0x0000\n');
fprintf(fid1,'setrl r26, #0xc222\n');
fprintf(fid1,'setrh r26, #0x0023\n');
fprintf(fid1,'dprc  mmac0=1\n');
fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3\n');


fprintf(fid1,'cmp r27,#1\n');
fprintf(fid1,'beq __wait_for_iow\n');

fprintf(fid1,'//slave ------------------------------------------\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',length);
%fprintf(fid1,'setrh r18,#0      //W[31:16]\n');
fprintf(fid1,'ldro r18,r4,#8\n');

fprintf(fid1,'setrl r19,#1      //H[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //H[31:16]\n');
fprintf(fid1,'setrl r20,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r20,#0      //C[31:16]\n');
fprintf(fid1,'setrl r21,#0      //local memory base address\n');
fprintf(fid1,'setrh r21,#0      //pool stride\n');
fprintf(fid1,'dstm0 slave0,mode=normal,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=64bit,outband=64bit\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait slave0\n');
fprintf(fid1,'b __wait_end\n');

fprintf(fid1,'__wait_for_iow:\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
%fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
%fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid1,'ldro r20,r4,#4\n');

%fprintf(fid1,'setrl r18,#%d   //channel length low  16bit\n',mod(ou_num,2^16));
%fprintf(fid1,'setrh r18,#%d   //channel length high 16bit\n',floor(ou_num/2^16));
fprintf(fid1,'ldro r18,r4,#32\n');

fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
fprintf(fid1,'iow bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow\n');

fprintf(fid1,'__wait_end:\n');

fprintf(fid1,'cmp r27,#1\n');
fprintf(fid1,'beq __exp_loop_end\n');

fprintf(fid1,'add r22,#0x100\n');
fprintf(fid1,'sub r27,#1\n');
fprintf(fid1,'b __loop_vec_exp\n');
fprintf(fid1,'__exp_loop_end:\n');
%1bit-sign     8bit-inte     23bit-frac

%%%%%%%%%%%%%%%%%%%
%%%%% vec_sum %%%%%
%%%%%%%%%%%%%%%%%%%
fprintf(fid1,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=p-rd0,rd=iord0\n');
fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0\n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0\n');
fprintf(fid1,'setrl r8, #0x%x       \n',1);
fprintf(fid1,'setrh r8, #0x%x       \n',0);
fprintf(fid1,'mnts sel=mas0-2,p1-iodat=r8  \n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=io-wr,din=pe\n');
fprintf(fid1,'mnts sel=p-wr,wr=iowr\n');
fprintf(fid1,'//-------------- master config ---------------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
%fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
fprintf(fid1,'ldro r7, r4, #24\n');
fprintf(fid1,'movl r8, r7\n');
fprintf(fid1,'ldro r7, r4, #28\n');
fprintf(fid1,'movl r9, r7\n');

fprintf(fid1,'setrl r10,#8    //SADDR\n');
%fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(o_addr,2^16));
%fprintf(fid1,'setrh r14,#%d                \n',floor(o_addr/2^16));
fprintf(fid1,'ldro r14,r4,#4\n');

fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
fprintf(fid1,'ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%fprintf(fid1,'setrl r15,#%d\n',in_mask*2^12);
fprintf(fid1,'ldro r7,r5,#8\n');
fprintf(fid1,'movl r15,r7\n');

fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setrh r23, #0       // SHIFT\n');
fprintf(fid1,'setrl r23, #0       \n');
fprintf(fid1,'setrl r24, #0x2202  // MMAC0\n');
fprintf(fid1,'setrl r25, #0x0000\n');
fprintf(fid1,'setrl r26, #0xc022\n');
fprintf(fid1,'setrh r26, #0x0123\n');
%fprintf(fid1,'mov   r27, #0x%x\n',ceil(length/2)-1);
fprintf(fid1,'ldro r27,r5,#12\n');

fprintf(fid1,'dprc  mmac0=1\n');
fprintf(fid1,'dprc  comshift=l4,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3,intgnet=l5,intgnet-mode=2\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
%fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
%fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid1,'ldro r20,r4,#4\n');

fprintf(fid1,'setrl r18,#4    //channel length low  16bit\n');
fprintf(fid1,'setrh r18,#0    //channel length high 16bit\n');
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
fprintf(fid1,'iow bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');

fprintf(fid1,'//-------------- iowr config -----------------\n');
%fprintf(fid1,'mov r7,#%d\n',o_addr);
fprintf(fid1,'ldro r7,r4,#4\n');

fprintf(fid1,'addm  r7, #0x2005\n');
fprintf(fid1,'ldr r6,[r7]\n');
fprintf(fid1,'//--------------------------------------------\n');

fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow\n');

fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'ldr r21,[r7]\n');
fprintf(fid1,'str r6,[r7]\n');
fprintf(fid1,'//--------------------------------------------\n');
%1bit-sign     8bit-inte     23bit-frac



%%%%%%%%%%%%%%%%%%%
%%%%%%% div %%%%%%%
%%%%%%%%%%%%%%%%%%%
fprintf(fid1,'mov r2,#0\n');
fprintf(fid1,'movl r0,#0x00\n');
fprintf(fid1,'movh r0,#0x80\n');% divident 1 (8,23)
%fprintf(fid1,'mov r21,#%d\n',o_addr);
%fprintf(fid1,'addm  r21, #0x2005\n');
%fprintf(fid1,'ldr r21,[r21]\n');% divisor
fprintf(fid1,'mov r1,#30\n');
fprintf(fid1,'mov r3,#1\n');
fprintf(fid1,'b __loop_main\n');
fprintf(fid1,'__loop_r0ger21:\n');
fprintf(fid1,'add r2,#1\n');
fprintf(fid1,'lsl r2,r3\n');
fprintf(fid1,'sub r0,r21\n');
fprintf(fid1,'lsl r0,r3\n');
fprintf(fid1,'sub r1,#1\n');
fprintf(fid1,'b __loop_main\n');
fprintf(fid1,'__loop_r0ltr21:\n');
fprintf(fid1,'lsl r2,r3\n');
fprintf(fid1,'lsl r0,r3\n');
fprintf(fid1,'sub r1,#1\n');
fprintf(fid1,'b __loop_main\n');
fprintf(fid1,'__loop_main:\n');
fprintf(fid1,'cmp r1,#0\n');
fprintf(fid1,'beq __div_loop_end\n');
fprintf(fid1,'cmp r0,r21\n');
fprintf(fid1,'bge __loop_r0ger21\n');
fprintf(fid1,'cmp r0,r21\n');
fprintf(fid1,'blt __loop_r0ltr21\n');
fprintf(fid1,'__div_loop_end:\n');
fprintf(fid1,'mov r8,r2\n');
%1bit-sign     1bit-inte     30bit-frac



%%%%%%%%%%%%%%%%%%%
%%%%%% scale %%%%%%
%%%%%%%%%%%%%%%%%%%
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=p-rd0,rd=iord0\n');
fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0\n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0\n');
fprintf(fid1,'mnts sel=mas0-2,p1-iodat=r8   \n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=io-wr,din=pe\n');
fprintf(fid1,'mnts sel=p-wr,wr=iowr\n');
fprintf(fid1,'//-------------- master config ---------------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
%fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
fprintf(fid1,'ldro r7, r4, #24\n');
fprintf(fid1,'movl r8, r7\n');
fprintf(fid1,'ldro r7, r4, #28\n');
fprintf(fid1,'movl r9, r7\n');

fprintf(fid1,'setrl r10,#8    //SADDR\n');
%fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(o_addr,2^16));
%fprintf(fid1,'setrh r14,#%d                \n',floor(o_addr/2^16));
fprintf(fid1,'ldro r14,r4,#4\n');

fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
fprintf(fid1,'ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%fprintf(fid1,'setrl r15,#%d\n',in_mask*2^12);
fprintf(fid1,'ldro r7,r5,#16\n');
fprintf(fid1,'movl r15,r7\n');

fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
%fprintf(fid1,'setrh r23, #%d       // SHIFT\n',38);%23+30-15=38
fprintf(fid1,'ldro r7,r5,#20\n');
fprintf(fid1,'movh r23,r7\n');

fprintf(fid1,'setrl r23, #0       \n');
fprintf(fid1,'setrl r24, #0x2202  // MMAC0\n');
fprintf(fid1,'setrl r25, #0x0000\n');
fprintf(fid1,'setrl r26, #0xc022\n');
fprintf(fid1,'setrh r26, #0x0023\n');
fprintf(fid1,'dprc  mmac0=1\n');
fprintf(fid1,'dprc  comshift=l5,outlayer=l6,outlayer-mode=1,layer3-mode=1,addtree=l3\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
%fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
%fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid1,'ldro r20,r4,#4\n');

%fprintf(fid1,'setrl r18,#%d   //channel length low  16bit\n',mod(ou_num,2^16));
%fprintf(fid1,'setrh r18,#%d   //channel length high 16bit\n',floor(ou_num/2^16));
fprintf(fid1,'ldro r18,r4,#32\n');

fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
fprintf(fid1,'iow bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow\n');
%1bit-sign     16bit-inte     15bit-frac

fprintf(fid1,'mov  r0, #0\n');
fprintf(fid1,'bl   lr\n');
%fprintf(fid1,'wait interrupt\n');
fclose(fid1);

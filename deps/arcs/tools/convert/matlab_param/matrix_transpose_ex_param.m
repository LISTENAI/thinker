%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
function[]=matrix_transpose_ex_param(filename, funcname, precision)
loop   =0;
sim_cnt=1;

i_addr    =  0x00000000;
o_addr    =  0x0000c000;

%precision = 8;%support 8bit and 32bit

row       = 10;
col       = 45;

i_inv = col*precision/8;
o_inv = row*precision/8;


%%%%%%%%%%%%%%%%%%%%%%% generate luna config file %%%%%%%%%%%%%%%%%%%%%%%%%%
fid2= fopen(filename,'w');
fprintf(fid2,'%s:\n', funcname);

% !!!loop 
fprintf(fid2, '//------------- 3d matrix ------------\n' )
fprintf(fid2, 'mov r3, #0\n'); % loop2
fprintf(fid2, '__loop2_transpose_start:\n');
fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2, '//------------- big_matrix ------------\n' )
fprintf(fid2, 'mov r2, #0\n'); % loop
fprintf(fid2, '__loop_transpose_start:\n');
fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid2, 'mov r1, r0\n')
fprintf(fid2, 'add r1, #52\n')
fprintf(fid2,'//===========\n');
fprintf(fid2,'//Load Matrix\n');
fprintf(fid2,'//===========\n');
fprintf(fid2,'//------------- memory config ------------\n');
fprintf(fid2,'memc  mode=1,access=1,grp0=1,grp1=1,grp2=1,grp3=1\n');
fprintf(fid2,'//-------------- connect -----------------\n');
fprintf(fid2,'mnts sel=p-rd0,rd=iord0\n');
fprintf(fid2,'mnts sel=io-rd0,inside=m0p0,outside=prd0\n');
fprintf(fid2,'mnts sel=mas0-1,p0-iodat=iord0\n');
fprintf(fid2,'mnts sel=p-rd1,rd=iord1\n');
fprintf(fid2,'mnts sel=io-rd1,inside=m0p1,outside=prd1\n');
fprintf(fid2,'mnts sel=mas0-2,p1-iodat=iord1\n');
fprintf(fid2,'mnts sel=slv0,din=m0l,mode=2\n');
fprintf(fid2,'mnts sel=grp0,lmwr=s0_0\n');
fprintf(fid2,'mnts sel=grp1,lmwr=s0_1\n');
fprintf(fid2,'mnts sel=grp2,lmwr=s0_2\n');
fprintf(fid2,'mnts sel=grp3,lmwr=s0_3\n');
fprintf(fid2,'//-------------- master config ---------------\n');
% fprintf(fid2,'setrl r8, #%d   //S\n',  mod(ceil(col*precision/64),256));
% fprintf(fid2,'setrh r8, #%d   //S\n',  mod(ceil(row/2),256));
fprintf(fid2, 'ldro r8, r1, #0\n');
% fprintf(fid2,'setrl r9, #%d   //T\n',floor(ceil(col*precision/64)/256));
% fprintf(fid2,'setrh r9, #%d   //T\n',floor(ceil(row/2)/256));
fprintf(fid2, 'ldro r9, r1, #4\n');
%if (i_addr_inv <= 16383) 
%        fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[10010100]\n');
%else 
%        fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00010100]\n');
%end 
fprintf(fid2, 'ldro r7, r1, #68 //lm_master_s0_i_interval0\n');
fprintf(fid2, 'cmp r7,#1\n');
fprintf(fid2, 'beq __lm_master_s0_i_interval0_1\n');
fprintf(fid2, 'b __lm_master_s0_i_interval0_0\n');

fprintf(fid2, '__lm_master_s0_i_interval0_1:\n');
fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[10010100]\n');
fprintf(fid2, 'b __lm_master_s0_i_interval0_exit\n');
fprintf(fid2, '__lm_master_s0_i_interval0_0:\n');
fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00010100]\n');
fprintf(fid2, 'b __lm_master_s0_i_interval0_exit\n');
fprintf(fid2, '__lm_master_s0_i_interval0_exit:\n');

fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
% fprintf(fid2,'setrl r10,#8    //SADDR\n');
% %fprintf(fid2,'setrh r10,#%d   //SADDR\n',  mod(col*precision*2/8,256));
% %fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(col*precision*2/8/256));
% fprintf(fid2,'setrh r10,#%d   //SADDR\n',  mod(i_inv*2,256)*256);
% fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(i_inv*2/256)*256);
% fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',  mod(i_addr,2^16));
% fprintf(fid2,'setrh r14,#%d                \n',floor(i_addr/2^16));
fprintf(fid2, 'ldro r10, r1, #8\n');
fprintf(fid2, 'ldro r7, r1, #12\n');
fprintf(fid2, 'movh r12, r7\n');
%fprintf(fid2, 'ldro r14, r1, #16\n');

fprintf(fid2, 'ldro r7, r0, #0\n'); 
fprintf(fid2, 'ldro r6, r0, #32\n'); 
fprintf(fid2, 'mul r6, r2\n');
fprintf(fid2, 'add r7, r6 //i_addr + loop_num*i_addr_inc\n');
fprintf(fid2, 'ldro r6, r0, #44\n');
fprintf(fid2, 'mul r6, r3\n');
fprintf(fid2, 'add r7, r6 //i_addr + loop_num2*i_addr_inc2\n');

fprintf(fid2, 'mov r14, r7\n');

fprintf(fid2, 'ldro r7,r0, #16\n');
fprintf(fid2, 'lsl r7,#1\n');
fprintf(fid2, 'cmp r7,#16383\n');
fprintf(fid2, 'ble __master_s2_p0_i_addr_inv_le_16383\n');
fprintf(fid2, 'b __master_s2_p0_i_addr_inv_other\n');

fprintf(fid2, '__master_s2_p0_i_addr_inv_le_16383:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
fprintf(fid2, 'b __master_s2_p0_i_addr_inv_exit\n');
fprintf(fid2, '__master_s2_p0_i_addr_inv_other:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
fprintf(fid2, 'b __master_s2_p0_i_addr_inv_exit\n');
fprintf(fid2, '__master_s2_p0_i_addr_inv_exit:\n');


% fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',  mod(i_addr+i_inv,2^16));
% fprintf(fid2,'setrh r14,#%d                \n',floor((i_addr+i_inv)/2^16));
%fprintf(fid2, 'ldro r14, r1, #20\n')

% !!!loop 
% i_addr + loop_num*i_addr_inc + loop_num2*i_addr_inc2
fprintf(fid2, 'ldro r7, r0, #0\n');       
fprintf(fid2, 'ldro r6, r0, #32\n'); 
fprintf(fid2, 'mul r6, r2\n');
fprintf(fid2, 'add r7, r6 //i_addr + loop_num*i_addr_inc\n');
fprintf(fid2, 'ldro r6, r0, #44\n');
fprintf(fid2, 'mul r6, r3\n');
fprintf(fid2, 'add r7, r6 //i_addr + loop_num2*i_addr_inc2\n');
fprintf(fid2, 'mov r14, r7\n');

fprintf(fid2, 'ldro r7, r0, #16\n');
fprintf(fid2, 'add r14, r7//iaddr + i_inv\n');


fprintf(fid2, 'ldro r7,r0, #16\n');
fprintf(fid2, 'lsl r7,#1\n');
fprintf(fid2, 'cmp r7,#16383\n');
fprintf(fid2, 'ble __master_s2_p1_i_addr_inv_le_16383\n');
fprintf(fid2, 'b __master_s2_p1_i_addr_inv_other\n');

fprintf(fid2, '__master_s2_p1_i_addr_inv_le_16383:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0010],cas[00001101]\n');
fprintf(fid2, 'b __master_s2_p1_i_addr_inv_exit\n');
fprintf(fid2, '__master_s2_p1_i_addr_inv_other:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0010],cas[00001101]\n');
fprintf(fid2, 'b __master_s2_p1_i_addr_inv_exit\n');
fprintf(fid2, '__master_s2_p1_i_addr_inv_exit:\n');



%if(precision==8)
%    fprintf(fid2,'setrl r15,#%d                \n',3*16+0*4+1);
%else
%    fprintf(fid2,'setrl r15,#%d                \n',1*16+0*4+2);
%end
fprintf(fid2, 'ldro r15, r1, #24\n');
fprintf(fid2,'ares mode=master,sel=select3,sel_data_sour4\n');
fprintf(fid2,'//-------------- slave config ----------------\n');
% fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',2*col);
% fprintf(fid2,'setrh r18,#0      //W[31:16]\n');
fprintf(fid2, 'ldro r18, r1, #28\n');
fprintf(fid2,'setrl r19,#1      //H[15: 0]\n');
fprintf(fid2,'setrh r19,#0      //H[31:16]\n');
% fprintf(fid2,'setrl r20,#%d     //C[15: 0]\n',ceil(row/2));
% fprintf(fid2,'setrh r20,#0      //C[31:16]\n');
fprintf(fid2, 'ldro r20, r1, #32\n');
fprintf(fid2,'setrl r21,#0      //lm_base_addr\n');
fprintf(fid2,'setrh r21,#0      //pool stride\n');


fprintf(fid2, 'ldro r7, r0, #24\n');
fprintf(fid2, 'cmp r7, #8 \n');
fprintf(fid2, 'beq __slave0_mode_i8 \n');
fprintf(fid2, 'cmp r7, #32 \n');
fprintf(fid2, 'beq __slave0_mode_i32 \n');
fprintf(fid2, '__slave0_mode_i8:\n');
%switch(precision)
%  case 8
    fprintf(fid2,'dstm0 slave0,inband=128bit\n');
    fprintf(fid2,'dstm0 slave0,outband=128bit\n');
    fprintf(fid2,'dstm0 slave0,blk=0\n');
    fprintf(fid2,'dstm0 slave0,mode=rotate\n');
    fprintf(fid2,'dstm0 slave0,precision=0\n');
    
fprintf(fid2, 'b __slave0_mode_exit\n');
fprintf(fid2, '__slave0_mode_i32:\n');
%  case 32
    fprintf(fid2,'dstm0 slave0,inband=128bit\n');
    fprintf(fid2,'dstm0 slave0,outband=128bit\n');
    fprintf(fid2,'dstm0 slave0,blk=0\n');
    fprintf(fid2,'dstm0 slave0,mode=normal\n');
    fprintf(fid2,'dstm0 slave0,precision=2\n');
%end
% fprintf(fid2,'b __slave0_mode_exit\n');
fprintf(fid2,'__slave0_mode_exit:\n');

fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0\n');
fprintf(fid2,'wait slave0\n');
fprintf(fid2,'//=============\n');
fprintf(fid2,'//Output Matrix\n');
fprintf(fid2,'//=============\n');
fprintf(fid2,'//------------------ connect --------------------\n');
fprintf(fid2,'mnts sel=mas0-0,mode=2\n');
fprintf(fid2,'mnts sel=mas0-1,p0-lmdat0=grp0,p0-lmdat1=grp1,p0-lmdat2=grp2,p0-lmdat3=grp3\n');
fprintf(fid2,'mnts sel=grp0,lmrd=m0p0_0\n');
fprintf(fid2,'mnts sel=grp1,lmrd=m0p0_1\n');
fprintf(fid2,'mnts sel=grp2,lmrd=m0p0_2\n');
fprintf(fid2,'mnts sel=grp3,lmrd=m0p0_3\n');
fprintf(fid2,'mnts sel=io-wr,din=m0l\n');
fprintf(fid2,'mnts sel=p-wr,wr=iowr\n');
fprintf(fid2,'//---------------- master config ----------------\n');
% fprintf(fid2,'setrl r8, #%d   //S\n',  mod(ceil(row/64*precision),256)+4*256);
% fprintf(fid2,'setrh r8, #%d   //S\n',  mod(ceil(col/2),256));
% fprintf(fid2,'setrl r9, #%d   //T\n',floor(ceil(row/64*precision)/256));
% fprintf(fid2,'setrh r9, #%d   //T\n',floor(ceil(col/2)/256));
fprintf(fid2, 'ldro r8, r1, #36\n');
fprintf(fid2, 'ldro r9, r1, #40\n');
fprintf(fid2,'setrl r18, #0\n');   % fix 2*2048 timeout 
fprintf(fid2,'ares mode=master,sel=select0,chs[0000],sel_row0,cmc[0010],ces[00000000]\n');
fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');

fprintf(fid2, 'ldro r7, r0, #24\n');
fprintf(fid2, 'cmp r7, #8 \n');
fprintf(fid2, 'beq __master_select2_i8 \n');
fprintf(fid2, 'cmp r7, #32 \n');
fprintf(fid2, 'beq __master_select2_i32 \n');
fprintf(fid2, '__master_select2_i8:\n');
%if(precision==8)
    % fprintf(fid2,'setrl r10,#1    //SADDR\n');
    % fprintf(fid2,'setrh r10,#%d   //SADDR\n',  mod(ceil(row/8),256));
    % fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(ceil(row/8)/256));
    fprintf(fid2, 'ldro r10, r1, #44\n');
    fprintf(fid2, 'ldro r7, r1, #48\n');
    fprintf(fid2, 'movh r12, r7\n');
    fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',0);
    fprintf(fid2,'setrh r14,#%d                \n',0);
    fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
    fprintf(fid2,'setrl r15,#%d                \n',3+1*2^2);
    fprintf(fid2,'setrl r16,#%d                 \n',3*2^8);
    fprintf(fid2,'ares mode=master,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour5,sel_dp0,dcl1\n');
%end
fprintf(fid2, 'b __master_select2_exit\n');
fprintf(fid2, '__master_select2_i32:\n');
%if(precision==32)
    % fprintf(fid2,'setrl r10,#%d   //SADDR\n',  mod(ceil(col/2),256));
    % fprintf(fid2,'setrh r10,#1    //SADDR\n');
    % fprintf(fid2,'setrl r12,#%d   //SADDR\n',floor(ceil(col/2)/256));
    % fprintf(fid2,'setrh r12,#0    //SADDR\n');
    fprintf(fid2, 'ldro r10, r1, #44\n');
    fprintf(fid2, 'ldro r12, r1, #48\n');
    fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',0);
    fprintf(fid2,'setrh r14,#%d                \n',0);
    fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
    fprintf(fid2,'setrl r15,#0                 \n');
    fprintf(fid2,'ares mode=master,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour5,sel_dp0,dcl1\n');
%end
% fprintf(fid2,'b __master_select2_exit\n');
fprintf(fid2,'__master_select2_exit:\n');

fprintf(fid2,'//----------------- iow config ------------------\n');
% fprintf(fid2,'setrl r20,#%d     //address low  16bit\n',mod(o_addr,2^16)  );
% fprintf(fid2,'setrh r20,#%d     //address high 16bit\n',floor(o_addr/2^16));
% fprintf(fid2,'setrl r18,#%d     //channel length low  16bit\n',mod(row*precision/8,2^16)  );
% fprintf(fid2,'setrh r18,#%d     //channel length high 16bit\n',floor(row*precision/8/2^16));
% fprintf(fid2,'setrl r19,#%d     //channel number\n',mod(col,2^16)  );
% fprintf(fid2,'setrh r19,#%d     //channel number\n',floor(col/2^16));
% fprintf(fid2,'setrl r21,#%d     //interval low  16bit\n',mod(o_inv,2^16));
% fprintf(fid2,'setrh r21,#%d     //interval high 16bit\n',floor(o_inv/2^16));
%fprintf(fid2, 'ldro r20, r1, #52\n');

% !!!loop 
% o_addr + loop_num*o_addr_inc + loop_num2*o_addr_inc2

fprintf(fid2, 'ldro r7, r0, #4\n'); 
fprintf(fid2, 'ldro r6, r0, #36\n'); 
fprintf(fid2, 'mul r6, r2\n');
fprintf(fid2, 'add r7, r6 //o_addr + loop_num*o_addr_inc\n');

fprintf(fid2, 'ldro r6, r0, #48\n');
fprintf(fid2, 'mul r6, r3\n');
fprintf(fid2, 'add r7, r6 //o_addr + loop_num2*o_addr_inc2\n');

fprintf(fid2, 'mov r20, r7\n');

fprintf(fid2, 'ldro r18, r1, #56\n');
fprintf(fid2, 'ldro r19, r1, #60\n');
fprintf(fid2, 'ldro r21, r1, #64\n');

fprintf(fid2,'iow bw=64bit,ch3=0,ch2=0,ch1=1,ch0=1\n');

fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0\n');
fprintf(fid2,'wait iow\n');
%fprintf(fid2,'wait interrupt\n');

% !!!loop 
fprintf(fid2, '//------------- big_matrix ------------\n');
fprintf(fid2, 'ldro r7, r0, #28 //loop_num\n');
fprintf(fid2, 'add r2, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'blt __loop_transpose_start\n');
fprintf(fid2, '__loop_transpose_exit:\n');
fprintf(fid2, '//--------------------------------------------\n');

fprintf(fid2, '//------------- 3d matrix ------------\n' )
fprintf(fid2, 'ldro r7, r0, #40 //loop_num2\n');
fprintf(fid2, 'add r3, #1\n');
fprintf(fid2, 'cmp r3, r7\n');
fprintf(fid2, 'blt __loop2_transpose_start\n');
fprintf(fid2, '__loop2_transpose_exit:\n');
fprintf(fid2, '//--------------------------------------------\n');

fprintf(fid2,'mov  r0, #0\n');
fprintf(fid2,'bl   lr\n');
fclose(fid2);

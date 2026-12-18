function matrix_transpose_param(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
loop   =0;
sim_cnt=1;

i_addr    =  0;
o_addr    =  0;

precision = 8;%support 8bit 16bit and 32bit

row       =320;
col       =160;

i_inv = col*precision/8;
o_inv = row*precision/8;


%%%%%%%%%%%%%%%%%%%%%%% offset %%%%%%%%%%%%%%%%%%%%%%%%%%

offset = 0;

i_addr_offset = offset; offset += 4;
o_addr_offset = offset; offset += 4;
precision_offset = offset; offset += 4;
row_offset = offset; offset += 4;
col_offset = offset; offset += 4;
i_inv_offset = offset; offset += 4;
o_inv_offset = offset; offset += 4;

loop_num_offset = offset; offset += 4;
i_addr_inc_offset = offset; offset += 4;
o_addr_inc_offset = offset; offset += 4;
loop_num2_offset = offset; offset += 4;
i_addr_inc2_offset = offset; offset += 4;
o_addr_inc2_offset = offset; offset += 4;

row_last_offset = offset; offset += 4;
col_last_offset = offset; offset += 4;

%%%%%%%%%%%%%%%%%%%%%%% generate luna config file %%%%%%%%%%%%%%%%%%%%%%%%%%
%fid2= fopen('test.s','w');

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

fprintf(fid2,'rst  sel=reset,hub,pecore,regtab1,regtab2,regtab3\n');

fprintf(fid2,'//================\n');
fprintf(fid2,'//load matrix\n'); 
fprintf(fid2,'//================\n');
fprintf(fid2,'//-------------- connect -----------------\n');
fprintf(fid2,'mnts sel=iord,ch0=m1\n');
fprintf(fid2,'mnts sel=mas1,p0=iord0\n');
fprintf(fid2,'mnts sel=slv,din=m1\n');
fprintf(fid2,'mnts sel=mem,wr=on\n');
fprintf(fid2,'//-------------- busrd/master config ---------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid2,'ldro r8, r0, #%d\n',i_addr_offset);

% !!!loop 
% i_addr + loop_num*i_addr_inc + loop_num2*i_addr_inc2
fprintf(fid2, 'ldro r7, r0, #%d\n', i_addr_offset); 
fprintf(fid2, 'andm r7,#0x7fff\n');
fprintf(fid2, 'ldro r6, r0, #%d\n', i_addr_inc_offset); 
fprintf(fid2, 'mul r6, r2\n');
fprintf(fid2, 'add r7, r6 //i_addr + loop_num*i_addr_inc\n');
fprintf(fid2, 'ldro r6, r0, #%d\n', i_addr_inc2_offset);
fprintf(fid2, 'mul r6, r3\n');
fprintf(fid2, 'add r7, r6 //i_addr + loop_num2*i_addr_inc2\n');

fprintf(fid2, 'mov r8, r7\n');


fprintf(fid2,'ldro r9, r0, #%d\n',i_inv_offset);

fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r7, r0, #%d\n',col_last_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r7, r0, #%d\n',col_offset);
fprintf(fid2,'ldro r6, r0, #%d\n',precision_offset);
fprintf(fid2,'mul r7, r6\n');
fprintf(fid2,'add r7, #255\n');
fprintf(fid2,'lsr r7, #8\n');
fprintf(fid2,'movl r12, r7\n');

fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r7, r0, #%d\n',row_last_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r7, r0, #%d\n',row_offset);
fprintf(fid2,'movl r13, r7\n');

fprintf(fid2,'setrh r13, #1 \n');
fprintf(fid2,'setrl r14, #1\n');
fprintf(fid2,'setrl r14, #1\n');
fprintf(fid2,'ares mode=master1,io=0,idle=0,extend=0,step=32\n');

fprintf(fid2,'ldro r7,r0,#%d\n', precision_offset);
fprintf(fid2,'cmp r7,#8\n');
fprintf(fid2,'beq __slave0_8\n');
fprintf(fid2,'cmp r7,#16\n');
fprintf(fid2,'beq __slave0_16\n');
fprintf(fid2,'cmp r7,#32\n');
fprintf(fid2,'beq __slave0_32\n');

fprintf(fid2,'//--------------slave config ----------------\n');
%switch precision
    %case 32
        fprintf(fid2,'__slave0_32:\n');

        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r7, #1\n');
        fprintf(fid2, 'cmp r2, r7\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r7, r0, #%d\n',col_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r7, r0, #%d\n',col_offset);
        fprintf(fid2,'movl r18, r7\n');
        fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');
        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r7, #1\n');
        fprintf(fid2, 'cmp r2, r7\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r7, r0, #%d\n',row_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r7, r0, #%d\n',row_offset);
        fprintf(fid2,'movl r19, r7\n');

        fprintf(fid2,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
        fprintf(fid2,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
        fprintf(fid2,'dstm0 slave0,mode=rotate,blk=1,format=0\n');
        fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
        fprintf(fid2,'dstm0 slave0,precision=2\n');
        fprintf(fid2,'b __slave0_exit\n');
    %case 16
        fprintf(fid2,'__slave0_16:\n');
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r7, #1\n');
        fprintf(fid2, 'cmp r2, r7\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r7, r0, #%d\n',col_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r7, r0, #%d\n',col_offset);
        fprintf(fid2,'movl r18, r7\n');
        fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');
        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r7, #1\n');
        fprintf(fid2, 'cmp r2, r7\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r7, r0, #%d\n',row_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r7, r0, #%d\n',row_offset);
        fprintf(fid2,'movl r19, r7\n');

        fprintf(fid2,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
        fprintf(fid2,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
        fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n');
        fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
        fprintf(fid2,'dstm0 slave0,precision=1\n');
        fprintf(fid2,'b __slave0_exit\n');
    %case 8
        fprintf(fid2,'__slave0_8:\n');
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r7, #1\n');
        fprintf(fid2, 'cmp r2, r7\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r7, r0, #%d\n',col_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r7, r0, #%d\n',col_offset);
        fprintf(fid2,'movl r18, r7\n');
        fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');
        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r7, #1\n');
        fprintf(fid2, 'cmp r2, r7\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r7, r0, #%d\n',row_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r7, r0, #%d\n',row_offset);
        fprintf(fid2,'movl r19, r7\n');

        fprintf(fid2,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
        fprintf(fid2,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
        fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n');
        fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
        fprintf(fid2,'dstm0 slave0,precision=0\n');
        fprintf(fid2,'b __slave0_exit\n');
        
%end

fprintf(fid2,'__slave0_exit:\n');

fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master1,start-slave0\n');
fprintf(fid2,'wait master1,slave0\n');


%%%%%  precision=8 load data again with offset 4bytes 

fprintf(fid2,'ldro r7,r0,#%d\n', precision_offset);
fprintf(fid2,'cmp r7,#8\n');
fprintf(fid2,'bne __load_fix_exit\n');

%if(precision==8)
    
    fprintf(fid2,'//-------------- connect -----------------\n');
    fprintf(fid2,'mnts sel=iord,ch0=m1\n');
    fprintf(fid2,'mnts sel=mas1,p0=iord0\n');
    fprintf(fid2,'mnts sel=slv,din=m1\n');
    fprintf(fid2,'mnts sel=mem,wr=on\n');
    fprintf(fid2,'//-------------- busrd/master config ---------------\n');
    fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
    %fprintf(fid2,'setr  r8,  #%d\n',i_addr+4);
    %fprintf(fid2,'ldro r8, r0, #%d\n',i_addr_offset);
    % !!!loop 
    % i_addr + loop_num*i_addr_inc + loop_num2*i_addr_inc2
    fprintf(fid2, 'ldro r7, r0, #%d\n', i_addr_offset); 
    fprintf(fid2, 'andm r7,#0x7fff\n');
    fprintf(fid2, 'ldro r6, r0, #%d\n', i_addr_inc_offset); 
    fprintf(fid2, 'mul r6, r2\n');
    fprintf(fid2, 'add r7, r6 //i_addr + loop_num*i_addr_inc\n');
    fprintf(fid2, 'ldro r6, r0, #%d\n', i_addr_inc2_offset);
    fprintf(fid2, 'mul r6, r3\n');
    fprintf(fid2, 'add r7, r6 //i_addr + loop_num2*i_addr_inc2\n');

    fprintf(fid2, 'mov r8, r7\n');

    fprintf(fid2,'add r8, #4\n');

    %fprintf(fid2,'setr  r9,  #%d\n',i_inv);
    fprintf(fid2,'ldro r9, r0, #%d\n',i_inv_offset);

    %fprintf(fid2,'setrl r13, #%d\n',row);
    fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
    fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
    fprintf(fid2, 'sub r7, #1\n');
    fprintf(fid2, 'cmp r2, r7\n');
    fprintf(fid2, 'bne #3\n');
    fprintf(fid2, 'ldro r13, r0, #%d\n',row_last_offset);
    fprintf(fid2, 'b #2\n');
    fprintf(fid2,'//---------------------------------------------------------------\n');
    fprintf(fid2,'ldro r13, r0, #%d\n',row_offset);

    fprintf(fid2,'setrh r13, #1 \n');
    fprintf(fid2,'setrl r14, #1\n');
    fprintf(fid2,'setrl r14, #1\n');
    %fprintf(fid2,'setrl r12, #%d\n',ceil(col*precision/256));

    fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
    fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
    fprintf(fid2, 'sub r7, #1\n');
    fprintf(fid2, 'cmp r2, r7\n');
    fprintf(fid2, 'bne #3\n');
    fprintf(fid2, 'ldro r7, r0, #%d\n',col_last_offset);
    fprintf(fid2, 'b #2\n');
    fprintf(fid2,'//---------------------------------------------------------------\n');
    fprintf(fid2,'ldro r7, r0, #%d\n',col_offset);
    fprintf(fid2,'ldro r6, r0, #%d\n',precision_offset);
    fprintf(fid2,'mul r7, r6\n');
    fprintf(fid2,'add r7, #255\n');
    fprintf(fid2,'lsr r7, #8\n');
    fprintf(fid2,'movl r12, r7\n');

    fprintf(fid2,'ares mode=master1,io=0,idle=0,extend=0,step=32\n');
    
    
    fprintf(fid2,'//--------------slave config ----------------\n');
  
    fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
    %fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',col);
    fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
    fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
    fprintf(fid2, 'sub r7, #1\n');
    fprintf(fid2, 'cmp r2, r7\n');
    fprintf(fid2, 'bne #3\n');
    fprintf(fid2, 'ldro r18, r0, #%d\n',col_last_offset);
    fprintf(fid2, 'b #2\n');
    fprintf(fid2,'//---------------------------------------------------------------\n');
    fprintf(fid2,'ldro r18, r0, #%d\n',col_offset);

    fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');
    %fprintf(fid2,'setrl r19,#%d     //C[15: 0]\n',row);
    fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
    fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
    fprintf(fid2, 'sub r7, #1\n');
    fprintf(fid2, 'cmp r2, r7\n');
    fprintf(fid2, 'bne #3\n');
    fprintf(fid2, 'ldro r19, r0, #%d\n',row_last_offset);
    fprintf(fid2, 'b #2\n');
    fprintf(fid2,'//---------------------------------------------------------------\n');
    fprintf(fid2,'ldro r19, r0, #%d\n',row_offset);

    fprintf(fid2,'setrl r20,#2048    //grp_oft_addr0[15: 0]\n');
    fprintf(fid2,'setrh r20,#6144    //grp_oft_addr1[15: 0]\n');
    fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n');
    fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
    fprintf(fid2,'dstm0 slave0,precision=0\n');
           
    fprintf(fid2,'//--------------------------------------------\n');
    fprintf(fid2,'init start-master1,start-slave0\n');
    fprintf(fid2,'wait master1,slave0\n');

%end

fprintf(fid2,'__load_fix_exit:\n');


fprintf(fid2,'//=============\n');
fprintf(fid2,'//Output Matrix\n');
fprintf(fid2,'//=============\n');
fprintf(fid2,'//-------------- connect -----------------\n');
fprintf(fid2,'mnts sel=mas0,p0=mem\n');
fprintf(fid2,'mnts sel=mem,rd0=on\n');
fprintf(fid2,'mnts sel=iowr,din=m0l\n');
% 
fprintf(fid2,'//---------------- master config ----------------\n');


fprintf(fid2,'ldro r7,r0,#%d\n', precision_offset);
fprintf(fid2,'cmp r7,#8\n');
fprintf(fid2,'beq __master0_8\n');
fprintf(fid2,'cmp r7,#16\n');
fprintf(fid2,'beq __master0_16\n');
fprintf(fid2,'cmp r7,#32\n');
fprintf(fid2,'beq __master0_32\n');

%switch precision
    %case 32
        fprintf(fid2,'__master0_32:\n');

        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');

        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r7, #1\n');
        fprintf(fid2, 'cmp r2, r7\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r7, r0, #%d\n',row_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r7, r0, #%d\n',row_offset);
        fprintf(fid2,'add r7, #1\n');
        fprintf(fid2,'lsr r7,#1\n');
        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r4, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r4, #1\n');
        fprintf(fid2, 'cmp r2, r4\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r6, r0, #%d\n',col_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r6, r0, #%d\n',col_offset);
        fprintf(fid2,'add r6, #3\n');
        fprintf(fid2,'lsr r6,#2\n');

        fprintf(fid2,'movl r8, r7   //S+T\n'); %cnt-0
        fprintf(fid2,'setrh r8, #%d   //S+T\n',8);  %cnt-0
        fprintf(fid2,'movl r9, r6   //S+T\n');
        fprintf(fid2,'setrl r10,#1   //S+T\n');  %cnt-2
        fprintf(fid2,'movl r11, r7   //S+T\n'); 
        %fprintf(fid2,'setrh r9, #%d   //R+W\n',0);     %cnt-3
        fprintf(fid2,'setrl r15,#%d                \n',0*2^4+0*2^2+3*2^0); %conj%
        fprintf(fid2,'setrl r16,#0x0300           \n');% S rshift 32bit
        fprintf(fid2,'setrh r17,#0x2    //rdlm_en\n');
        fprintf(fid2,'setrl r19,#0x2    \n');
        fprintf(fid2,'setrl r20,#0       //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'setrh r20,#4096    //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
        fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp1,dcl0\n');
        fprintf(fid2,'b __master0_exit\n');
    %case 16
        fprintf(fid2,'__master0_16:\n');

        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');

        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r7, #1\n');
        fprintf(fid2, 'cmp r2, r7\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r7, r0, #%d\n',row_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r7, r0, #%d\n',row_offset);
        fprintf(fid2,'add r7, #3\n');
        fprintf(fid2,'lsr r7,#2\n');
        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r4, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r4, #1\n');
        fprintf(fid2, 'cmp r2, r4\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r6, r0, #%d\n',col_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r6, r0, #%d\n',col_offset);
        fprintf(fid2,'add r6, #3\n');
        fprintf(fid2,'lsr r6,#2\n');

        fprintf(fid2,'movl r8, r7   //S+T\n'); %cnt-0
        fprintf(fid2,'setrh r8, #%d   //S+T\n',8);  %cnt-0
        fprintf(fid2,'movl r9, r6   //S+T\n');
        fprintf(fid2,'setrl r10,#1   //S+T\n');  %cnt-2
        fprintf(fid2,'movl r11, r7   //S+T\n'); 
        fprintf(fid2,'setrl r15,#%d                \n',0*2^4+1*2^2+2*2^0); %conj%
        fprintf(fid2,'setrl r16,#0x0200           \n');% S rshift 32bit
        fprintf(fid2,'setrh r17,#0x2    //rdlm_en\n');
        fprintf(fid2,'setrl r19,#0x2    \n');
        fprintf(fid2,'setrl r20,#0       //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'setrh r20,#4096    //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
        fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp1,dcl0\n');
        fprintf(fid2,'b __master0_exit\n');
    %case 8
        fprintf(fid2,'__master0_8:\n');
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');

        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r7, #1\n');
        fprintf(fid2, 'cmp r2, r7\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r7, r0, #%d\n',row_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r7, r0, #%d\n',row_offset);
        fprintf(fid2,'add r7, #3\n');
        fprintf(fid2,'lsr r7,#2\n');
        fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
        fprintf(fid2, 'ldro r4, r0, #%d //loop_num\n', loop_num_offset);
        fprintf(fid2, 'sub r4, #1\n');
        fprintf(fid2, 'cmp r2, r4\n');
        fprintf(fid2, 'bne #3\n');
        fprintf(fid2, 'ldro r6, r0, #%d\n',col_last_offset);
        fprintf(fid2, 'b #2\n');
        fprintf(fid2,'//---------------------------------------------------------------\n');
        fprintf(fid2,'ldro r6, r0, #%d\n',col_offset);
        fprintf(fid2,'add r6, #7\n');
        fprintf(fid2,'lsr r6,#3\n');

        fprintf(fid2,'movl r8, r7   //S+T\n'); %cnt-0
        fprintf(fid2,'setrh r8, #%d   //S+T\n',8);  %cnt-0
        fprintf(fid2,'setrl r9, #2   //S+T\n');  %cnt-2
        fprintf(fid2,'setrl r10,#1   //S+T\n');  %cnt-0
        fprintf(fid2,'setrl r11,#2048   //S+T\n');  %cnt-2
        fprintf(fid2,'movl r12, r7   //S+T\n');
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
        fprintf(fid2,'movl r8, r6   //S+T\n');
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row1,cmc[00000000],ces[00]\n');
        fprintf(fid2,'setrl r15,#%d                \n',1*2^4+1*2^2+1*2^0); %conj%
        fprintf(fid2,'setrh r16,#0x0002           \n');% S rshift 32bit
        fprintf(fid2,'setrh r17,#0x2    //rdlm_en\n');
        fprintf(fid2,'setrl r19,#0x2    \n');
        fprintf(fid2,'setrl r20,#0       //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'setrh r20,#4096    //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over4,eac[0000],cas[00010101]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0001],sel_counter_line1,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp1,dcl0\n');
        fprintf(fid2,'b __master0_exit\n');
%end
fprintf(fid2,'__master0_exit:\n');

fprintf(fid2,'//-------------- iowr config -----------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');


%fprintf(fid2,'ldro r20, r0, #%d\n', o_addr_offset);

% !!!loop 
% o_addr + loop_num*o_addr_inc + loop_num2*o_addr_inc2

fprintf(fid2, 'ldro r7, r0, #%d\n', o_addr_offset); 
fprintf(fid2, 'ldro r6, r0, #%d\n', o_addr_inc_offset); 
fprintf(fid2, 'mul r6, r2\n');
fprintf(fid2, 'add r7, r6 //o_addr + loop_num*o_addr_inc\n');

fprintf(fid2, 'ldro r6, r0, #%d\n', o_addr_inc2_offset);
fprintf(fid2, 'mul r6, r3\n');
fprintf(fid2, 'add r7, r6 //o_addr + loop_num2*o_addr_inc2\n');

fprintf(fid2, 'mov r20, r7\n');

fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r6, r0, #%d\n',row_last_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r6, r0, #%d\n', row_offset);
fprintf(fid2,'ldro r5, r0, #%d\n', precision_offset);
fprintf(fid2,'mul r6,r5\n');
fprintf(fid2,'lsr r6, #3\n');
fprintf(fid2,'mov r18, r6   //channel length low  16bit\n');
fprintf(fid2,'//--------------row_last_offset/col_last_offset ----------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
fprintf(fid2, 'sub r7, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'bne #3\n');
fprintf(fid2, 'ldro r7, r0, #%d\n',col_last_offset);
fprintf(fid2, 'b #2\n');
fprintf(fid2,'//---------------------------------------------------------------\n');
fprintf(fid2,'ldro r7, r0, #%d\n', col_offset);
fprintf(fid2,'movl r19, r7   //channel number\n');

fprintf(fid2,'ldro r7, r0, #%d\n', o_inv_offset);
fprintf(fid2,'mov r21, r7   //interval\n');

fprintf(fid2,'ldro r7,r0,#%d\n', precision_offset);
fprintf(fid2,'cmp r7,#8\n');
fprintf(fid2,'beq __iowr_8\n');
fprintf(fid2,'cmp r7,#16\n');
fprintf(fid2,'beq __iowr_16_32\n');
fprintf(fid2,'cmp r7,#32\n');
fprintf(fid2,'beq __iowr_16_32\n');

%if (precision==8)
    fprintf(fid2,'__iowr_8:\n');
    fprintf(fid2,'iowr bw=%dbit,ch3=1,ch2=1,ch1=1,ch0=1\n',32);
    fprintf(fid2,'b __iowr_exit\n');
%else
    fprintf(fid2,'__iowr_16_32:\n');
    fprintf(fid2,'iowr bw=%dbit,ch3=1,ch2=1,ch1=1,ch0=1\n',64);
    fprintf(fid2,'b __iowr_exit\n');
%end
fprintf(fid2,'__iowr_exit:\n');

fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0,start-iowr\n');
fprintf(fid2,'wait master0,iowr\n');
%fprintf(fid2,'wait interrupt\n');

% !!!loop 
fprintf(fid2, '//------------- big_matrix ------------\n');
fprintf(fid2, 'ldro r7, r0, #%d //loop_num\n', loop_num_offset);
fprintf(fid2, 'add r2, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'blt __loop_transpose_start\n');
fprintf(fid2, '__loop_transpose_exit:\n');
fprintf(fid2, '//--------------------------------------------\n');

fprintf(fid2, '//------------- 3d matrix ------------\n' )
fprintf(fid2, 'ldro r7, r0, #%d //loop_num2\n', loop_num2_offset);
fprintf(fid2, 'add r3, #1\n');
fprintf(fid2, 'cmp r3, r7\n');
fprintf(fid2, 'blt __loop2_transpose_start\n');
fprintf(fid2, '__loop2_transpose_exit:\n');
fprintf(fid2, '//--------------------------------------------\n');

fprintf(fid2,'ldro r7,r0,#%d\n',i_addr_offset);
fprintf(fid2,'lsr r7,#31\n');
fprintf(fid2,'cmp r7,#1\n');
fprintf(fid2,'bne #3\n');
fprintf(fid2,'mov r0,#0\n');
fprintf(fid2,'wait interrupt\n');
fprintf(fid2,'mov r0,#0\n');
fprintf(fid2,'b lr\n');


fclose(fid2);

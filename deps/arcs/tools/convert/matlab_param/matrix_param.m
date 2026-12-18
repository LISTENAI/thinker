%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
function[]=matrix_param(filename, funcname, i_precision, o_precision)
loop    = 0;
sim_cnt = 1;

i_addr_m0   = 244;
i_addr_m1   = 26;

o_addr      = 0;

M           = 512;
N           = 16;
L           = 512;

%i_precision = 8; %8/16/32
i_interval0= N*i_precision/8;
i_interval1= L*i_precision/8;

%o_precision = 8 ; %6/16/32
%o_interval  = 37;
o_interval = L*o_precision/8;
%o_interval = 162;

if(o_interval<L*o_precision/8)
    error('wrong o_interval\n');
end

%o_rshift    = 20;
o_rshift    = 7;
m0_bit4_en  = 0;
m1_bit4_en = 0;
m0_in_flash = 0;
m1_in_flash = 0;
bias_in_flash = 0;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%mode = '08bit_4x8_8x4'
%mode = '16bit_4x2_2x4'
%mode = '32bit_2x2_2x2'
switch(o_precision)
    case 8
        ou_type=0;
        outlayer_mode=3;
       %if(i_precision==32)
       %    outlayer_mode=4;
       %else
       %    outlayer_mode=3;
       %end
    case 16
        ou_type=1;
        outlayer_mode=2;
    case 32
        ou_type=2;
        outlayer_mode=1;
end

switch(i_precision)
  case 8
      s_cnt = ceil(N/8);
      if(N>8)
          t_cnt = 0;
      else
          t_cnt = 1;
      end
      r_cnt = ceil(L/4);
      h_cnt = ceil(M/2);
      r_addr= ceil(N/8);
      h_addr= ceil(N/8);
      s_rota= 3;
      h_rota= 2;
      dp_w  = 0;
      dp_c  = 1;
      dp_h  = 2;
      mmac  = hex2dec('0000');
      bs_l  = 5;
      bs_r  = 3;
      shift = o_rshift;
      shift_mode=3;
      in_type=3;
      split  =1;
      intgr_l=ceil(N/8);
      dprol = 2;
      dpror = 2;
      addtr= 0;
      outlay_merge=1;
  case 16
      s_cnt = ceil(N/2);
      if(N>2)
          t_cnt = 0;
      else
          t_cnt = 1;
      end
      r_cnt = ceil(L/4);
      h_cnt = ceil(M/4);
      r_addr= ceil(N/2);
      h_addr= ceil(N/2);
      s_rota= 2;%log2(2*16/8);
      h_rota= 3;%log2(4*16/8);
      dp_w  = 2;
      dp_c  = 0;
      dp_h  = 3;
      mmac  = hex2dec('1101');
      bs_l  = 0 ;
      bs_r  = 2;
      shift = o_rshift;
      shift_mode=3;
      in_type=3;
      split  =1;
      intgr_l=ceil(N/4);
      dprol= 3;
      dpror= 3;
      addtr= 0;
      outlay_merge=1;
   case 32
      %s_cnt = ceil(N/2);
      s_cnt = N;
      if(N>2)
          t_cnt = 0;
      else
          t_cnt = 1;
      end

      r_cnt = ceil(L/2);
      h_cnt = ceil(M/2);
      %r_addr= ceil(N/2);
      r_addr= N;
      %h_addr= ceil(N/2);
      h_addr= N;
      s_rota= 3;%log2(2*32/8);
      h_rota= 3;%log2(2*32/8);
      dp_w  = 3;
      dp_c  = 0;
      dp_h  = 3;
      mmac  = hex2dec('2202');
      bs_l  = 1;
      bs_r  = 0;
      shift = o_rshift;
      shift_mode=3;
      in_type=3;
      split  =0;
      intgr_l=ceil(N/1);
      dprol= 3;
      dpror= 3;
      addtr= 0;
     %if(o_precision==8)
     %    outlay_merge=1;
     %else
     %    outlay_merge=0;
     %end
      outlay_merge=0;

end

switch(i_precision)
   case 8
        p0_rota = 768;
        p1_rota = 4;
   case 16
        p0_rota = 768;
        p1_rota = 4;
   case 32
        p0_rota = 0;
        p1_rota = 3;
end

%%%%  recombine cnt0,cnt1,cnt2,cnt3 max value  %%%%

r8_value_low = mod(ceil(N*i_precision/64),256)+mod(0,256)*2^8;
r8_value_hig = mod(M,256)+mod(0,256)*2^8;
r9_value_low = floor(ceil(N*i_precision/64)/256)+floor(0/256)*2^8;
r9_value_hig = floor(M/256)+floor(0/256)*2^8;





%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%
fid2= fopen(filename,'w');
fprintf(fid2,'%s:\n', funcname);
fprintf(fid2, 'mov r1, r0\n')
fprintf(fid2, 'add r1, #100\n')

% !!!loop 
fprintf(fid2, '//------------- big_matrix ------------\n' )
fprintf(fid2, 'mov r2, #0 //loop_num_0\n');
fprintf(fid2, '__loop_load_left_matrix_start:\n');
fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid2,'//================\n');
fprintf(fid2,'//load left matrix\n');
fprintf(fid2,'//================\n');
fprintf(fid2,'//------------- memory config ------------\n');
fprintf(fid2,'memc  mode=1,access=1,grp0=1,grp1=1\n');
fprintf(fid2,'//-------------- connect -----------------\n');

fprintf(fid2, 'ldro r7, r0, #76 //m0_in_flash\n');
fprintf(fid2, 'cmp r7, #1 \n');
fprintf(fid2, 'beq __mnts_flash_1\n');
fprintf(fid2, 'cmp r7, #0 \n');
fprintf(fid2, 'beq __mnts_flash_0\n');

fprintf(fid2, '__mnts_flash_1:\n');
fprintf(fid2,'mnts sel=io-ahb,rd=m0p0\n');
fprintf(fid2,'mnts sel=mas0-1,p0-iodat=ioahb\n');
fprintf(fid2, 'b __mnts_flash_exit\n');
fprintf(fid2, '__mnts_flash_0:\n');
fprintf(fid2,'mnts sel=io-rd0,inside=m0p0,outside=prd0\n');
fprintf(fid2,'mnts sel=p-rd0,rd=iord0\n');
fprintf(fid2,'mnts sel=mas0-1,p0-iodat=iord0\n');
fprintf(fid2, 'b __mnts_flash_exit\n');
fprintf(fid2, '__mnts_flash_exit:\n');

fprintf(fid2,'mnts sel=grp0,lmwr=s0_0\n');
fprintf(fid2,'mnts sel=grp1,lmwr=s0_1\n');

fprintf(fid2, 'ldro r7, r0, #24\n');
fprintf(fid2, 'cmp r7, #8 \n');
fprintf(fid2, 'beq __mnts_slv0_i8 \n');
fprintf(fid2, 'cmp r7, #32 \n');
fprintf(fid2, 'beq __mnts_slv0_i32 \n');

%if(i_precision==32)
  fprintf(fid2, '__mnts_slv0_i32:\n');
	fprintf(fid2,'mnts sel=slv0,din=m0l,mode=1\n');
  fprintf(fid2, 'b __mnts_slv0_exit\n');
%else
  fprintf(fid2, '__mnts_slv0_i8:\n');
	fprintf(fid2,'mnts sel=slv0,din=m0l\n');
  fprintf(fid2,'b __mnts_slv0_exit\n');
%end

fprintf(fid2,'__mnts_slv0_exit:\n');

fprintf(fid2,'//--------------slave config ----------------\n');
%fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',N);
%fprintf(fid2,'setrh r18,#0      //W[31:16]\n');
%fprintf(fid2,'setrl r19,#1      //H[15: 0]\n');
%fprintf(fid2,'setrh r19,#0      //H[31:16]\n');
%fprintf(fid2,'setrl r20,#%d     //C[15: 0]\n',M);
%fprintf(fid2,'setrh r20,#0      //C[31:16]\n');
%fprintf(fid2,'setrl r21,#0      //lm_base_addr\n');
%fprintf(fid2,'setrh r21,#0      //pool stride\n');
fprintf(fid2, 'ldro r18, r1, #0\n');
fprintf(fid2, 'ldro r19, r1, #4\n');
fprintf(fid2, 'ldro r20, r1, #8\n');
fprintf(fid2, 'ldro r21, r1, #12\n');


fprintf(fid2, 'ldro r7, r0, #24\n');
fprintf(fid2, 'cmp r7, #8 \n');
fprintf(fid2, 'beq __dstm0_slave0_i8 \n');
fprintf(fid2, 'cmp r7, #32 \n');
fprintf(fid2, 'beq __dstm0_slave0_i32 \n');
fprintf(fid2, '__dstm0_slave0_i8:\n');
%switch(i_precision)
%    case 8
      fprintf(fid2,'dstm0 slave0,mode=rotate,format=1\n');
      fprintf(fid2,'dstm0 slave0,inband=64bit\n');
    	fprintf(fid2,'dstm0 slave0,blk=1\n');
      fprintf(fid2,'dstm0 slave0,precision=0\n');
		  fprintf(fid2,'dstm0 slave0,outband=128bit\n');
fprintf(fid2, 'b __dstm0_slave0_exit\n');
fprintf(fid2, '__dstm0_slave0_i32:\n');
%  case 32
      fprintf(fid2,'dstm0 slave0,mode=rotate,format=1\n');
      fprintf(fid2,'dstm0 slave0,inband=64bit\n');
    	fprintf(fid2,'dstm0 slave0,blk=0\n');
      fprintf(fid2,'dstm0 slave0,precision=2\n');
		  fprintf(fid2,'dstm0 slave0,outband=64bit\n');
%end
% fprintf(fid2,'b __dstm0_slave0_exit\n');
fprintf(fid2,'__dstm0_slave0_exit:\n');


fprintf(fid2,'//-------------- master config ---------------\n');
%fprintf(fid2,'setrl r8, #%d   //S\n',r8_value_low);
%fprintf(fid2,'setrh r8, #%d   //S\n',r8_value_hig);
%fprintf(fid2,'setrl r9, #%d   //T\n',r9_value_low);
%fprintf(fid2,'setrh r9, #%d   //T\n',r9_value_hig);
fprintf(fid2, 'ldro r8, r1, #16\n');
fprintf(fid2, 'ldro r9, r1, #20\n');

%if(i_interval0 <=16383 & (~m0_bit4_en)|| i_interval0/2 <= 16383 & m0_bit4_en )
%        fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[10010100]\n');
%else
%        fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00010100]\n');
%end

fprintf(fid2, 'ldro r7, r1, #176 //llm_master_s0_i_interval0\n');
fprintf(fid2, 'cmp r7,#1\n');
fprintf(fid2, 'beq __llm_master_s0_i_interval0_1\n');
fprintf(fid2, 'b __llm_master_s0_i_interval0_0\n');

fprintf(fid2, '__llm_master_s0_i_interval0_1:\n');
fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[10010100]\n');
fprintf(fid2, 'b __llm_master_s0_i_interval0_exit\n');
fprintf(fid2, '__llm_master_s0_i_interval0_0:\n');
fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00010100]\n');
fprintf(fid2, 'b __llm_master_s0_i_interval0_exit\n');
fprintf(fid2, '__llm_master_s0_i_interval0_exit:\n');


fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
%fprintf(fid2,'setrl r10,#8    //SADDR\n');
%fprintf(fid2,'setrh r10,#%d   //SADDR\n',mod(i_interval0,256)*256);
%fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(i_interval0/256)*256);
%fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr_m0,2^16));
%fprintf(fid2,'setrh r14,#%d                \n',floor(i_addr_m0/2^16));
fprintf(fid2, 'ldro r10, r1, #24\n');
fprintf(fid2, 'ldro r7, r1, #28\n');
fprintf(fid2, 'movh r12, r7\n');
fprintf(fid2, 'ldro r14, r1, #32\n');
fprintf(fid2, 'ldro r7, r0, #52 //i_addr_m0_inc\n');
fprintf(fid2, 'mul r7, r2\n');
% !!!loop 
% i_addr_m0 + loop_num_0*i_addr_m0_inc
fprintf(fid2, 'add r14, r7 //i_addr_m0 + loop_num_0*i_addr_m0_inc\n');


fprintf(fid2, 'ldro r7, r1, #168 //llm_master_s2_i_interval0\n');
fprintf(fid2, 'cmp r7,#1\n');
fprintf(fid2, 'beq __master_s2_p0_i_interval0_1\n');
fprintf(fid2, 'b __master_s2_p0_i_interval0_0\n');

fprintf(fid2, '__master_s2_p0_i_interval0_1:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over3,eac[0010],cas[00001101]\n');
fprintf(fid2, 'b __master_s2_p0_i_interval0_exit\n');
fprintf(fid2, '__master_s2_p0_i_interval0_0:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
fprintf(fid2, 'b __master_s2_p0_i_interval0_exit\n');
fprintf(fid2, '__master_s2_p0_i_interval0_exit:\n');


fprintf(fid2, 'ldro r7, r0, #88 //m0_bit4_en\n');
fprintf(fid2, 'cmp r7, #0x1 \n');
fprintf(fid2, 'beq __llm_master_s2_bit4_1\n');
fprintf(fid2, 'cmp r7, #0x0 \n');
fprintf(fid2, 'beq __llm_master_s2_bit4_0\n');

fprintf(fid2, '__llm_master_s2_bit4_1:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over8,eac[0000],cas[00000001]\n');
fprintf(fid2, 'b __llm_master_s2_bit4_exit \n');
fprintf(fid2, '__llm_master_s2_bit4_0:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid2, 'b __llm_master_s2_bit4_exit \n');

fprintf(fid2, '__llm_master_s2_bit4_exit:\n');

fprintf(fid2,'ares mode=master,sel=select3,sel_data_sour1\n');
fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0\n');
fprintf(fid2,'wait slave0\n');

% !!!loop 
fprintf(fid2, '//------------- big_matrix ------------\n' )
fprintf(fid2, 'mov r3, #0 //loop_num_1\n');
fprintf(fid2, '__loop_load_right_matrix_start:\n');
fprintf(fid2, 'mov r13, #0 //fix loop error\n');
fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2,'//=================\n');
fprintf(fid2,'//load right matrix\n');
fprintf(fid2,'//=================\n');
fprintf(fid2,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr\n');
fprintf(fid2,'//------------- memory config ------------\n');
fprintf(fid2,'memc  mode=1,access=1,grp2=1,grp3=1,grp4=1,grp5=1\n');
fprintf(fid2,'//-------------- connect -----------------\n');

fprintf(fid2, 'ldro r7, r0, #80 //m1_in_flash\n');
fprintf(fid2, 'cmp r7, #1 \n');
fprintf(fid2, 'beq __lrm_mnts_flash_1\n');
fprintf(fid2, 'cmp r7, #0 \n');
fprintf(fid2, 'beq __lrm_mnts_flash_0\n');

fprintf(fid2, '__lrm_mnts_flash_1:\n');
fprintf(fid2,'mnts sel=io-ahb,rd=m0p0\n');
fprintf(fid2,'mnts sel=mas0-1,p0-iodat=ioahb\n');
fprintf(fid2, 'b __lrm_mnts_flash_exit\n');
fprintf(fid2, '__lrm_mnts_flash_0:\n');
fprintf(fid2,'mnts sel=p-rd1,rd=iord1\n');
fprintf(fid2,'mnts sel=io-rd1,inside=m0p0,outside=prd1\n');
fprintf(fid2,'mnts sel=mas0-1,p0-iodat=iord1\n');
fprintf(fid2, 'b __lrm_mnts_flash_exit\n');
fprintf(fid2, '__lrm_mnts_flash_exit:\n');


fprintf(fid2,'mnts sel=grp2,lmwr=s0_0\n');
fprintf(fid2,'mnts sel=grp3,lmwr=s0_1\n');
fprintf(fid2,'mnts sel=grp4,lmwr=s0_2\n');
fprintf(fid2,'mnts sel=grp5,lmwr=s0_3\n');

fprintf(fid2, 'ldro r7, r0, #24\n');
fprintf(fid2, 'cmp r7, #8 \n');
fprintf(fid2, 'beq __mnts_slv0_lrm_i8 \n');
fprintf(fid2, 'cmp r7, #32 \n');
fprintf(fid2, 'beq __mnts_slv0_lrm_i32 \n');

%switch(i_precision)
%    case 8
    fprintf(fid2, '__mnts_slv0_lrm_i8:\n');
		fprintf(fid2,'mnts sel=slv0,din=m0l\n');
    fprintf(fid2, 'b __mnts_slv0_lrm_exit\n');
%  case 32
    fprintf(fid2, '__mnts_slv0_lrm_i32:\n');
		fprintf(fid2,'mnts sel=slv0,din=m0l,mode=1\n');
    fprintf(fid2,'b __mnts_slv0_lrm_exit\n');
%end

fprintf(fid2,'__mnts_slv0_lrm_exit:\n');

fprintf(fid2,'//--------------slave config ----------------\n');
%fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',L);
%fprintf(fid2,'setrh r18,#0      //W[31:16]\n');
%fprintf(fid2,'setrl r19,#1      //H[15: 0]\n');
%fprintf(fid2,'setrh r19,#0      //H[31:16]\n');
%fprintf(fid2,'setrl r20,#%d     //C[15: 0]\n',N);
%fprintf(fid2,'setrh r20,#0      //C[31:16]\n');
%fprintf(fid2,'setrl r21,#0      //lm_base_addr\n');
%fprintf(fid2,'setrh r21,#0      //pool stride\n');
fprintf(fid2, 'ldro r18, r1, #36\n');
fprintf(fid2, 'ldro r19, r1, #40\n');
fprintf(fid2, 'ldro r20, r1, #44\n');
fprintf(fid2, 'ldro r21, r1, #48\n');

fprintf(fid2, 'ldro r7, r0, #24\n');
fprintf(fid2, 'cmp r7, #8 \n');
fprintf(fid2, 'beq __dstm0_slave0_lrm_i8 \n');
fprintf(fid2, 'cmp r7, #32 \n');
fprintf(fid2, 'beq __dstm0_slave0_lrm_i32 \n');
fprintf(fid2, '__dstm0_slave0_lrm_i8:\n');
%switch(i_precision)
%    case 8
        fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,precision=0\n');
        fprintf(fid2,'dstm0 slave0,inband=64bit\n');
        fprintf(fid2,'dstm0 slave0,blk=0\n');
        fprintf(fid2,'dstm0 slave0,precision=0\n');
        fprintf(fid2,'dstm0 slave0,outband=256bit\n');
fprintf(fid2, 'b __dstm0_slave0_lrm_exit\n');
fprintf(fid2, '__dstm0_slave0_lrm_i32:\n');
%  case 32
        fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,precision=0\n');
        fprintf(fid2,'dstm0 slave0,inband=64bit\n');  
        fprintf(fid2,'dstm0 slave0,blk=1\n');
        fprintf(fid2,'dstm0 slave0,precision=2\n');
        fprintf(fid2,'dstm0 slave0,outband=64bit\n');
%end
% fprintf(fid2,'b __dstm0_slave0_lrm_exit\n');
fprintf(fid2,'__dstm0_slave0_lrm_exit:\n');

fprintf(fid2,'//-------------- master config ---------------\n');
%fprintf(fid2,'setrl r8, #%d   //S\n',mod(ceil(L*i_precision/64),256));
%fprintf(fid2,'setrh r8, #%d   //S\n',mod(N,256));
%fprintf(fid2,'setrl r9, #%d   //T\n',floor(ceil(L*i_precision/64)/256));
%fprintf(fid2,'setrh r9, #%d   //T\n',floor(N/256));
fprintf(fid2, 'ldro r8, r1, #52\n');
fprintf(fid2, 'ldro r9, r1, #56\n');
%if(i_interval1 <= 16383 & (~m1_bit4_en)) || (i_interval1/2 <= 16383 & (m1_bit4_en))
%    fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[10010100]\n');
%else 
%    fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00010100]\n');
%end

fprintf(fid2, 'ldro r7, r1, #180 //lrm_master_s0_i_interval1\n');
fprintf(fid2, 'cmp r7,#1\n');
fprintf(fid2, 'beq __lrm_master_s0_i_interval1_1\n');
fprintf(fid2, 'b __lrm_master_s0_i_interval1_0\n');

fprintf(fid2, '__lrm_master_s0_i_interval1_1:\n');
fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[10010100]\n');
fprintf(fid2, 'b __lrm_master_s0_i_interval1_exit\n');
fprintf(fid2, '__lrm_master_s0_i_interval1_0:\n');
fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00010100]\n');
fprintf(fid2, 'b __lrm_master_s0_i_interval1_exit\n');
fprintf(fid2, '__lrm_master_s0_i_interval1_exit:\n');


fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
%fprintf(fid2,'setrl r10,#8    //SADDR\n');
%fprintf(fid2,'setrh r10,#%d   //SADDR\n',mod(i_interval1,256)*256);
%fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(i_interval1/256)*256);
%fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr_m1,2^16));
%fprintf(fid2,'setrh r14,#%d                \n',floor(i_addr_m1/2^16));
fprintf(fid2, 'ldro r10, r1, #60\n');
fprintf(fid2, 'ldro r7, r1, #64\n');
fprintf(fid2, 'movh r12, r7\n');
fprintf(fid2, 'ldro r14, r1, #68\n');
fprintf(fid2, 'ldro r7, r0, #56 //i_addr_m1_inc\n');
fprintf(fid2, 'mul r7, r3\n');
% !!!loop 
% i_addr_m1 + loop_num_1*i_addr_m1_inc
fprintf(fid2, 'add r14, r7 //i_addr_m1 + loop_num_1*i_addr_m1_inc\n');


fprintf(fid2, 'ldro r7, r1, #172 //llm_master_s2_i_interval1\n');
fprintf(fid2, 'cmp r7,#1\n');
fprintf(fid2, 'beq __master_s2_p0_i_interval1_1\n');
fprintf(fid2, 'b __master_s2_p0_i_interval1_0\n');

fprintf(fid2, '__master_s2_p0_i_interval1_1:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over3,eac[0010],cas[00001101]\n');
fprintf(fid2, 'b __master_s2_p0_i_interval1_exit\n');
fprintf(fid2, '__master_s2_p0_i_interval1_0:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
fprintf(fid2, 'b __master_s2_p0_i_interval1_exit\n');
fprintf(fid2, '__master_s2_p0_i_interval1_exit:\n');


fprintf(fid2, 'ldro r7, r0, #92 //m1_bit4_en\n');
fprintf(fid2, 'cmp r7, #0x1 \n');
fprintf(fid2, 'beq __lrm_master_s2_bit4_1\n');
fprintf(fid2, 'cmp r7, #0x0 \n');
fprintf(fid2, 'beq __lrm_master_s2_bit4_0\n');

fprintf(fid2, '__lrm_master_s2_bit4_1:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over8,eac[0000],cas[00000001]\n');
fprintf(fid2, 'b __lrm_master_s2_bit4_exit \n');
fprintf(fid2, '__lrm_master_s2_bit4_0:\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid2, 'b __lrm_master_s2_bit4_exit \n');

fprintf(fid2, '__lrm_master_s2_bit4_exit:\n');

fprintf(fid2,'ares mode=master,sel=select3,sel_data_sour1\n');
fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0\n');
fprintf(fid2,'wait slave0\n');





fprintf(fid2,'//==========\n');
fprintf(fid2,'//caculation\n');
fprintf(fid2,'//==========\n');
fprintf(fid2,'//----------------- memory config ---------------\n');
fprintf(fid2,'memc  mode=1,access=1,grp0=1,grp1=1,grp2=1,grp3=1,grp4=1,grp5=1\n');
fprintf(fid2,'//------------------ connect --------------------\n');
fprintf(fid2, 'ldro r7, r0, #96 //bias_en\n');
fprintf(fid2, 'cmp r7, #0x01 \n');
fprintf(fid2, 'beq __cc_mnts_bias_1 \n');
fprintf(fid2, 'cmp r7, #0x00 \n');
fprintf(fid2, 'beq __cc_mnts_bias_0 \n');

fprintf(fid2, '__cc_mnts_bias_1:\n');

    fprintf(fid2, 'ldro r7, r0, #84 //bias_in_flash\n');
    fprintf(fid2, 'cmp r7, #0x01 \n');
    fprintf(fid2, 'beq __cc_mnts_bias_in_flash_1 \n');
    fprintf(fid2, 'cmp r7, #0x00 \n');
    fprintf(fid2, 'beq __cc_mnts_bias_in_flash_0 \n');
    
    fprintf(fid2, '__cc_mnts_bias_in_flash_1:\n');
        fprintf(fid2,'mnts sel=io-ahb,rd=3\n');
        fprintf(fid2,'mnts sel=pe,row=m0h,col=m0l\n');
        fprintf(fid2,'mnts sel=io-wr,din=pe\n');
        fprintf(fid2,'mnts sel=p-wr,wr=iowr\n');
        fprintf(fid2,'mnts sel=mas0-1,p0-iodat=ioahb,p0-lmdat0=grp2,p0-lmdat1=grp3,p0-lmdat2=grp4,p0-lmdat3=grp5\n');
    fprintf(fid2, 'b __cc_mnts_bias_in_flash_exit\n');

    fprintf(fid2, '__cc_mnts_bias_in_flash_0:\n');
        fprintf(fid2,'mnts sel=p-rd0,rd=iord0\n');
        fprintf(fid2,'mnts sel=io-rd0,inside=3,outside=prd0\n');
        fprintf(fid2,'mnts sel=pe,row=m0h,col=m0l\n');
        fprintf(fid2,'mnts sel=io-wr,din=pe\n');
        fprintf(fid2,'mnts sel=p-wr,wr=iowr\n');
        fprintf(fid2,'mnts sel=mas0-1,p0-iodat=iord0,p0-lmdat0=grp2,p0-lmdat1=grp3,p0-lmdat2=grp4,p0-lmdat3=grp5\n');
    fprintf(fid2, 'b __cc_mnts_bias_in_flash_exit\n');
    fprintf(fid2,'__cc_mnts_bias_in_flash_exit:\n');

    fprintf(fid2,'mnts sel=mas0-2,p1-lmdat0=grp0,p1-lmdat1=grp1\n');

fprintf(fid2, 'b __cc_mnts_bias_exit\n');

fprintf(fid2, '__cc_mnts_bias_0:\n');
    fprintf(fid2,'mnts sel=pe,row=m0h,col=m0l\n');
    fprintf(fid2,'mnts sel=io-wr,din=pe\n');
    fprintf(fid2,'mnts sel=p-wr,wr=iowr\n');
    fprintf(fid2,'mnts sel=mas0-1,p0-lmdat0=grp2,p0-lmdat1=grp3,p0-lmdat2=grp4,p0-lmdat3=grp5\n');
    fprintf(fid2,'mnts sel=mas0-2,p1-lmdat0=grp0,p1-lmdat1=grp1\n');
fprintf(fid2,'b __cc_mnts_bias_exit\n');

fprintf(fid2,'__cc_mnts_bias_exit:\n');

fprintf(fid2,'mnts sel=grp0,lmrd=m0p1_0\n');
fprintf(fid2,'mnts sel=grp1,lmrd=m0p1_1\n');
fprintf(fid2,'mnts sel=grp2,lmrd=m0p0_0\n');
fprintf(fid2,'mnts sel=grp3,lmrd=m0p0_1\n');
fprintf(fid2,'mnts sel=grp4,lmrd=m0p0_2\n');
fprintf(fid2,'mnts sel=grp5,lmrd=m0p0_3\n');

fprintf(fid2, 'ldro r7, r0, #24 //i_precision\n');
fprintf(fid2, 'cmp r7, #0x20 \n');
fprintf(fid2, 'bne __mnts_mas0_cc_exit \n');
fprintf(fid2, 'mnts sel=mas0-0,mode0=1,mode1=1 //32bit\n');
fprintf(fid2, '__mnts_mas0_cc_exit:\n');

fprintf(fid2,'//-------------- master config ---------------\n');
%fprintf(fid2,'setrl r8, #%d   //S+T\n',mod(s_cnt,256)+mod(t_cnt,256)*256);
%fprintf(fid2,'setrh r8, #%d   //R+W\n',mod(r_cnt,256)+16*256);
%fprintf(fid2,'setrl r9, #%d   //S+T\n',floor(s_cnt/256)+floor(t_cnt/256)*256);
%fprintf(fid2,'setrh r9,#%d    //\n',floor(r_cnt/256));
fprintf(fid2, 'ldro r8, r1, #72\n');
fprintf(fid2, 'ldro r9, r1, #76\n');
fprintf(fid2,'ares mode=master,sel=select0,chs[0000],sel_row0,cmc[1010],ces[00000000]\n');
%fprintf(fid2,'setrl r8, #%d   //S+T\n',mod(h_cnt,256)+0*256);
%fprintf(fid2,'setrh r8, #%d   //R+W\n',mod(0,256)+0*256);
%fprintf(fid2,'setrl r9, #%d   //S+T\n',floor(h_cnt/256)+0*256);
%fprintf(fid2,'setrh r9,#%d    //\n',0);
fprintf(fid2, 'ldro r8, r1, #80\n');
fprintf(fid2, 'ldro r9, r1, #84\n');
fprintf(fid2,'ares mode=master,sel=select0,chs[0000],sel_row1,cmc[0000],ces[00000000]\n');

fprintf(fid2, 'ldro r7, r0, #96 //bias_en\n');
fprintf(fid2, 'cmp r7, #1\n');
fprintf(fid2, 'beq __cc_master_select1_bias_1\n');
fprintf(fid2, 'cmp r7, #0\n');
fprintf(fid2, 'beq __cc_master_select1_bias_0\n');

fprintf(fid2, '__cc_master_select1_bias_1:\n')
fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour1,sel_en_line0,elf[0000],efcs[00001010]\n');
fprintf(fid2, 'b __cc_master_select1_bias_exit\n')
fprintf(fid2, '__cc_master_select1_bias_0:\n')
fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00001010]\n');
fprintf(fid2, 'b __cc_master_select1_bias_exit\n')
fprintf(fid2, '__cc_master_select1_bias_exit:\n')

%fprintf(fid2,'setrl r10,#1    //SADDR+TADDR\n');
%fprintf(fid2,'setrh r10,#%d   //RADDR+WADDR\n',mod(r_addr,256));
%fprintf(fid2,'setrl r11,#%d   //HADDR+CADDR\n',0);
%fprintf(fid2,'setrh r11,#%d   //HADDR+CADDR\n',0);
%fprintf(fid2,'setrl r12,#%d   //HADDR+CADDR\n',0);
%fprintf(fid2,'setrh r12,#%d   //HADDR+CADDR\n',floor(r_addr/256)+0*2^8);
%fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',mod(0,2^16));
%fprintf(fid2,'setrh r14,#%d                \n',floor(0/2^16));
fprintf(fid2, 'ldro r10, r1, #88\n');
fprintf(fid2, 'ldro r11, r1, #92\n');
fprintf(fid2, 'ldro r12, r1, #96\n');
fprintf(fid2, 'ldro r14, r1, #100\n');
fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over4,eac[0000],cas[00010101]\n');
%fprintf(fid2,'setrh r10,#%d   //RADDR+WADDR\n',0);
%fprintf(fid2,'setrl r11,#%d   //HADDR+CADDR\n',mod(h_addr,256));
%fprintf(fid2,'setrh r11,#%d   //HADDR+CADDR\n',0);
%fprintf(fid2,'setrl r12,#%d   //HADDR+CADDR\n',0);
%fprintf(fid2,'setrh r12,#%d   //HADDR+CADDR\n',0);
%fprintf(fid2,'setrl r13,#%d   //HADDR+CADDR\n',floor(h_addr/256));
%fprintf(fid2,'setrh r13,#%d   //HADDR+CADDR\n',0);
fprintf(fid2, 'ldro r7, r1, #104\n');
fprintf(fid2, 'movh r10, r7\n');
fprintf(fid2, 'ldro r11, r1, #108\n');
fprintf(fid2, 'ldro r12, r1, #112\n');
fprintf(fid2, 'ldro r13, r1, #116\n');

fprintf(fid2, 'ldro r7, r0, #96 //bias_en\n');  %fix bias r17
fprintf(fid2, 'cmp r7, #1\n');
fprintf(fid2, 'setrl r6,#%d                \n',2^13);
fprintf(fid2, 'setrh r6,#%d                \n',2*2^6);%bias cnt selc
fprintf(fid2, 'cmoveq r17,r6 //fix bias r17\n');
%fprintf(fid2,'setrl r17,#%d                \n',2^13);
%fprintf(fid2,'setrh r17,#%d                \n',2*2^6);%bias cnt selc

fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00010101]\n');
%fprintf(fid2,'setrl r15,#%d                \n',dp_w*16+dp_h*4+dp_c);
%fprintf(fid2,'setrl r16,#%d            \n',p0_rota);% R rshift 32bit
fprintf(fid2, 'ldro r7, r1, #120\n');
fprintf(fid2, 'movl r15, r7\n');
fprintf(fid2, 'ldro r7, r1, #124\n');
fprintf(fid2, 'movl r16, r7\n');

fprintf(fid2, 'ldro r7, r0, #24\n');
fprintf(fid2, 'cmp r7, #8 \n');
fprintf(fid2, 'beq __master_select3_0_i8 \n');
fprintf(fid2, 'cmp r7, #32 \n');
fprintf(fid2, 'beq __master_select3_0_i32 \n');
fprintf(fid2, '__master_select3_0_i8:\n');
%switch(i_precision)
%      case 8
              fprintf(fid2,'ares mode=master,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour5,sel_dp0,dcl2\n');
fprintf(fid2, 'b __master_select3_0_exit\n');
fprintf(fid2, '__master_select3_0_i32:\n');
%      case 32
              fprintf(fid2,'ares mode=master,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour5,sel_dp0,dcl0\n');
%end
% fprintf(fid2,'b __master_select3_0_exit\n');
fprintf(fid2,'__master_select3_0_exit:\n');

%fprintf(fid2,'setrl r15,#%d                \n',0);
%fprintf(fid2,'setrl r16,#%d            \n',p1_rota);% S rshift 64bit
fprintf(fid2, 'ldro r7, r1, #128\n');
fprintf(fid2, 'movl r15, r7\n');
fprintf(fid2, 'ldro r7, r1, #132\n');
fprintf(fid2, 'movl r16, r7\n');

fprintf(fid2, 'ldro r7, r0, #24\n');
fprintf(fid2, 'cmp r7, #8 \n');
fprintf(fid2, 'beq __master_select3_1_i8 \n');
fprintf(fid2, 'cmp r7, #32 \n');
fprintf(fid2, 'beq __master_select3_1_i32 \n');
fprintf(fid2, '__master_select3_1_i8:\n');
%switch(i_precision)
%      case 8
              fprintf(fid2,'ares mode=master,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour5,sel_dp1,dcl1\n');
fprintf(fid2, 'b __master_select3_1_exit\n');
fprintf(fid2, '__master_select3_1_i32:\n');
%      case 32
              fprintf(fid2,'ares mode=master,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour5,sel_dp1,dcl0\n');
%end
% fprintf(fid2,'b __master_select3_1_exit\n');
fprintf(fid2,'__master_select3_1_exit:\n');

fprintf(fid2, 'ldro r7, r0, #96 //bias_en\n');
fprintf(fid2, 'cmp r7, #1\n');
fprintf(fid2, 'bne __dprc_bias_exit\n');

fprintf(fid2, '__dprc_bias_1:\n')
fprintf(fid2, '//------------- bias ------------\n' )
%fprintf(fid2,'setrl r17,#%d                \n',2^13);
%fprintf(fid2,'setrh r17,#%d                \n',2*2^6);%bias cnt selc
%fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_bias_addr,2^16));
%fprintf(fid2,'setrh r14,#%d                \n',floor(i_bias_addr/2^16));
fprintf(fid2, 'ldro r14, r0, #68 //i_addr_bias\n');
fprintf(fid2, 'ldro r7, r0, #72 //i_addr_bias_inc\n');
fprintf(fid2, 'mul r7, r2\n');
% !!!loop 
% i_addr_bias + loop_num_0*i_addr_bias_inc
fprintf(fid2, 'add r14, r7 //i_addr_bias + loop_num_0*i_addr_bias_inc\n');
fprintf(fid2, '//------------- bias ------------\n' )
fprintf(fid2, 'b __dprc_bias_exit\n')

fprintf(fid2, '__dprc_bias_exit:\n')

fprintf(fid2,'//---------------- pe config -----------------\n');
%fprintf(fid2,'setrl r24, #0x%x   // MMAC\n',mmac);
%fprintf(fid2,'setrh r23, #0x%x   // MMAC\n',shift);
%fprintf(fid2,'setrl r26, #0x%x%x%x\n',(shift_mode*2^6),bs_r,bs_l);
%fprintf(fid2,'setrh r26, #0x%x%x%x%x\n',outlay_merge,(split*4+addtr),ou_type,in_type);
%fprintf(fid2,'setrl r27, #%d    // integr length\n',intgr_l-1);
%fprintf(fid2,'setrh r27, #0     // integr length\n');
fprintf(fid2, 'ldro r7, r1, #136\n');
fprintf(fid2, 'movl r24, r7\n');
fprintf(fid2, 'ldro r7, r1, #140\n');
fprintf(fid2, 'movh r23, r7\n');
fprintf(fid2, 'ldro r26, r1, #144\n');
fprintf(fid2, 'ldro r27, r1, #148\n');


fprintf(fid2, 'ldro r7, r0, #24\n'); #i
fprintf(fid2, 'ldro r6, r0, #28\n'); #o 
fprintf(fid2, 'lsl r7, #8\n');
fprintf(fid2, 'add r7, r6\n');  # i#_o#
fprintf(fid2, 'cmp r7, #0x2008 \n');
fprintf(fid2, 'beq __dprc_0_i32_o8 \n');
fprintf(fid2, 'cmp r7, #0x2020 \n');
fprintf(fid2, 'beq __dprc_0_i32_o32 \n');
fprintf(fid2, 'cmp r7, #0x808 \n');
fprintf(fid2, 'beq __dprc_0_i8_o8 \n');
fprintf(fid2, 'cmp r7, #0x820 \n');
fprintf(fid2, 'beq __dprc_0_i8_o32 \n');
%if(i_precision==32)
    %if(o_precision==8)
    fprintf(fid2, '__dprc_0_i32_o8:\n');
    fprintf(fid2,'dprc  mmac0=1\n');
    fprintf(fid2,'dprc  addtree=l3,intgnet=l5,comshift=l4,outlayer=l6,intgnet-mode=2,outlayer-mode=%d,layer3-mode=1\n',3);
    fprintf(fid2, 'b __dprc_0_exit\n');
    %else
    fprintf(fid2, '__dprc_0_i32_o32:\n');
    fprintf(fid2,'dprc  mmac0=1\n');
    fprintf(fid2,'dprc  addtree=l3,intgnet=l5,comshift=l4,outlayer=l6,intgnet-mode=2,outlayer-mode=%d,layer3-mode=1\n',1);
    fprintf(fid2, 'b __dprc_0_exit\n');
    %end   
%else  
    %if(o_precision==8)
    fprintf(fid2, '__dprc_0_i8_o8:\n');
    fprintf(fid2,'dprc  mmac0=1\n');
    fprintf(fid2,'dprc  intgnet=l3,comshift=l4,outlayer=l6,intgnet-mode=1,outlayer-mode=%d\n',3);
    fprintf(fid2, 'b __dprc_0_exit\n');
    %else
    fprintf(fid2, '__dprc_0_i8_o32:\n');
    fprintf(fid2,'dprc  mmac0=1\n');
    fprintf(fid2,'dprc  intgnet=l3,comshift=l4,outlayer=l6,intgnet-mode=1,outlayer-mode=%d\n',1);
    fprintf(fid2, 'b __dprc_0_exit\n');
    %end     
%end
fprintf(fid2,'__dprc_0_exit:\n');


fprintf(fid2,'//---------------- iow config -----------------\n');
%fprintf(fid2,'setrl r20,#%d     //address low  16bit\n',mod(o_addr,2^16)  );
%fprintf(fid2,'setrh r20,#%d     //address high 16bit\n',floor(o_addr/2^16));
%fprintf(fid2,'setrl r18,#%d     //channel length low  16bit\n',mod(L*o_precision/8,2^16)  );
%fprintf(fid2,'setrh r18,#%d     //channel length high 16bit\n',floor(L*o_precision/8/2^16));
%fprintf(fid2,'setrl r19,#%d     //channel number\n',mod(M,2^16)  );
%fprintf(fid2,'setrh r19,#%d     //channel number\n',floor(M/2^16));
%fprintf(fid2,'setrl r21,#%d     //interval low  16bit\n',mod(o_interval,2^16));
%fprintf(fid2,'setrh r21,#%d     //interval high 16bit\n',floor(o_interval/2^16));
fprintf(fid2, 'ldro r20, r1, #152\n');

% !!!loop 
% o_addr + loop_num_0*o_addr_inc_0 + loop_num_1*o_addr_inc_1

fprintf(fid2, 'ldro r7, r0, #60 //o_addr_inc_0\n');
fprintf(fid2, 'mul r7, r2\n');
fprintf(fid2, 'add r20, r7 //o_addr + loop_num_0*o_addr_inc_0\n');
fprintf(fid2, 'ldro r7, r0, #64 //o_addr_inc_0\n');
fprintf(fid2, 'mul r7, r3\n');
fprintf(fid2, 'add r20, r7 //o_addr + loop_num_1*o_addr_inc_1\n');

fprintf(fid2, 'ldro r18, r1, #156\n');
fprintf(fid2, 'ldro r19, r1, #160\n');
fprintf(fid2, 'ldro r21, r1, #164\n');

fprintf(fid2, 'ldro r7, r0, #24\n'); #i
fprintf(fid2, 'ldro r6, r0, #28\n'); #o 
fprintf(fid2, 'lsl r7, #8\n');
fprintf(fid2, 'add r7, r6\n');  # i#_o#
fprintf(fid2, 'cmp r7, #0x2008 \n');
fprintf(fid2, 'beq __iow_0_i32_o8 \n');
fprintf(fid2, 'cmp r7, #0x2020 \n');
fprintf(fid2, 'beq __iow_0_i32_o32 \n');
fprintf(fid2, 'cmp r7, #0x808 \n');
fprintf(fid2, 'beq __iow_0_i8_o8 \n');
fprintf(fid2, 'cmp r7, #0x820 \n');
fprintf(fid2, 'beq __iow_0_i8_o32 \n');

%if(i_precision==32)
%    switch(o_precision)
fprintf(fid2, '__iow_0_i32_o8:\n');
%        case 8
            fprintf(fid2,'iow bw=16bit,ch3=0,ch2=0,ch1=1,ch0=1\n');
fprintf(fid2, 'b __iow_0_exit\n');

fprintf(fid2, '__iow_0_i32_o32:\n');
%        case 32
            fprintf(fid2,'iow bw=64bit,ch3=0,ch2=0,ch1=1,ch0=1\n');
fprintf(fid2, 'b __iow_0_exit\n');
%    end
%else
%    switch(o_precision)
fprintf(fid2, '__iow_0_i8_o8:\n');
%        case 8
            fprintf(fid2,'iow bw=32bit,ch3=0,ch2=0,ch1=1,ch0=1\n');
fprintf(fid2, 'b __iow_0_exit\n');

fprintf(fid2, '__iow_0_i8_o32:\n');
%        case 32
            fprintf(fid2,'iow bw=128bit,ch3=0,ch2=0,ch1=1,ch0=1\n');
fprintf(fid2, 'b __iow_0_exit\n');
%    end
%end
% fprintf(fid2,'b __dprc_0_exit\n');
fprintf(fid2,'__iow_0_exit:\n');

fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0\n');
fprintf(fid2,'wait iow\n');
%fprintf(fid2,'wait interrupt\n');

% !!!loop 

fprintf(fid2, '//------------- big_matrix ------------\n' )
fprintf(fid2, 'ldro r7, r0, #48 //loop_num_1\n');
fprintf(fid2, 'add r3, #1\n');
fprintf(fid2, 'cmp r3, r7\n');
fprintf(fid2, 'blt __loop_load_right_matrix_start\n');
fprintf(fid2, '__loop_load_right_matrix_exit:\n');

fprintf(fid2, 'ldro r7, r0, #44 //loop_num_0\n');
fprintf(fid2, 'add r2, #1\n');
fprintf(fid2, 'cmp r2, r7\n');
fprintf(fid2, 'blt __loop_load_left_matrix_start\n');
fprintf(fid2, '__loop_load_left_matrix_exit:\n');
fprintf(fid2, '//--------------------------------------------\n' )

fprintf(fid2,'mov  r0, #0\n');
fprintf(fid2,'bl   lr\n');
fclose(fid2);

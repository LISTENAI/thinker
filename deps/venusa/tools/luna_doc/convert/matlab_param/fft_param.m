function fft_param(filename, funcname)
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);

fprintf(fid1,'//===============\n');
fprintf(fid1,'//load input data\n');
fprintf(fid1,'//===============\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3,iord,hub,pecore\n');

fprintf(fid1, 'mov r1, #0\n');

fprintf(fid1, 'ldro r2, r0, #32 // complex_mode0\n');
fprintf(fid1, 'cmp r2, #0\n');
fprintf(fid1, 'beq __lid_complex_1_mode0_12\n');
fprintf(fid1, 'cmp r2, #1\n');
fprintf(fid1, 'beq __lid_complex_1_mode0_34\n');
fprintf(fid1, 'cmp r2, #2\n');
fprintf(fid1, 'beq __lid_complex_0_mode0_12\n');
fprintf(fid1, 'b __pe_and_slave\n');

fprintf(fid1, '__lid_complex_1_mode0_12:\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
fprintf(fid1,'mnts sel=slv,din=m0l\n');
fprintf(fid1,'mnts sel=mem,wr=on\n');
fprintf(fid1,'//-------------- master config ---------------\n');
fprintf(fid1,'//-------------- load input data stage 0 ---------------\n');
fprintf(fid1, 'ldro r7, r0, #36\n');
fprintf(fid1, 'movl r8, r7\n');
fprintf(fid1, 'setrl r10,#32\n');
fprintf(fid1, 'ldro r7, r0, #40\n');
fprintf(fid1, 'movl r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #44\n');
fprintf(fid1, 'movh r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #48\n');
fprintf(fid1, 'movl r15, r7\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp0,sel_data_sour3\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1,sel_data_sour3\n');
fprintf(fid1,'//-------------- load input data stage 1 ---------------\n');
fprintf(fid1,'//--------------slave config ----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1, 'ldro r7, r0, #52\n');
fprintf(fid1, 'movl r18, r7\n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
fprintf(fid1,'setrl r19,#2      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');
fprintf(fid1,'//-------------- load input data stage 2 ---------------\n');
fprintf(fid1,'init start-master0,start-slave0,start-iord\n');
fprintf(fid1,'wait master0,slave0\n');
fprintf(fid1,'movl r23,r38\n');
fprintf(fid1,'add r1, r23\n');
fprintf(fid1, 'b __pe_and_slave\n');

fprintf(fid1, '__lid_complex_1_mode0_34:\n');
fprintf(fid1,'//-------------- load input data stage 0 ---------------\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
fprintf(fid1,'mnts sel=slv,din=m0l\n');
fprintf(fid1,'mnts sel=mem,wr=on\n');
fprintf(fid1,'seti mnt_mode,clr=0\n');
fprintf(fid1, 'ldro r7, r0, #36\n');
fprintf(fid1, 'movl r8, r7\n');
fprintf(fid1, 'setrl r10,#32\n');
fprintf(fid1, 'ldro r7, r0, #40\n');
fprintf(fid1, 'movl r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #44\n');
fprintf(fid1, 'movh r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #48\n');
fprintf(fid1, 'movl r15, r7\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour3\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1,sel_data_sour3\n');
fprintf(fid1,'//-------------- load input data stage 1 ---------------\n');
fprintf(fid1,'//--------------slave config ----------------\n');
fprintf(fid1, 'ldro r7, r0, #52\n');
fprintf(fid1, 'movl r18, r7\n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');
fprintf(fid1,'//-------------- load input data stage 2 ---------------\n');
fprintf(fid1,'init start-master0,start-slave0,start-iord\n');
fprintf(fid1,'wait master0,slave0\n'); 
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1, 'ldro r7, r0, #56\n');
fprintf(fid1, 'movl r8, r7\n');
fprintf(fid1,'setrl r10,#32    //SADDR\n');
fprintf(fid1, 'ldro r7, r0, #60\n');
fprintf(fid1, 'movl r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #64\n');
fprintf(fid1, 'movh r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #68\n');
fprintf(fid1, 'movl r15, r7\n');
fprintf(fid1, 'ares mode=master0,sel=select3,sel_dp1,sel_data_sour3\n');
fprintf(fid1, 'setrh r15, #%d\n', 1*2^0);
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp0,sel_data_sour3\n');
fprintf(fid1,'//-------------- load input data stage 3 ---------------\n');
fprintf(fid1,'//--------------slave config ----------------\n');
fprintf(fid1, 'ldro r7, r0, #72\n');
fprintf(fid1, 'movl r18, r7\n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1, 'ldro r7, r0, #76\n');
fprintf(fid1, 'movh r19, r7\n');
fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');%
fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');%
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2,reverse_wr=1\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit,fftkeep=1\n');
fprintf(fid1,'seti mnt_mode,clr=1\n');
fprintf(fid1,'init start-master0,start-slave0,start-iord\n');
fprintf(fid1,'wait master0,slave0\n'); %% read conj recover data from 1~N/2
fprintf(fid1,'movl r23,r38\n');
fprintf(fid1,'add r1, r23\n');
fprintf(fid1, 'ldro r7, r0, #80\n');
fprintf(fid1, 'mov r18, r7\n');
fprintf(fid1,'ldm r18,{r8,r9} \n');
fprintf(fid1,'setr r9, #0   //S\n');
fprintf(fid1, 'seti mem_mode,we=2,addr=0\n')
fprintf(fid1,'seti mem_mode,we=3,addr=1024\n');
fprintf(fid1, 'b __pe_and_slave\n');

fprintf(fid1, '__lid_complex_0_mode0_12:\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=iord1\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
fprintf(fid1,'mnts sel=slv,din=m0l\n');
fprintf(fid1,'mnts sel=mem,wr=on\n');
fprintf(fid1,'//-------------- load input data stage 0 ---------------\n');
fprintf(fid1, 'ldro r7, r0, #36\n');
fprintf(fid1, 'movl r8, r7\n');
fprintf(fid1, 'setrl r10, #16\n');
fprintf(fid1, 'ldro r7, r0, #40\n');
fprintf(fid1, 'movl r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #44\n');
fprintf(fid1, 'movh r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #48\n');
fprintf(fid1, 'movl r15, r7\n');
fprintf(fid1,'setrh r17,#0x2000\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,dcl5,sel_data_sour3\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1,sel_data_sour3\n');
fprintf(fid1,'//-------------- load input data stage 1 ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1, 'ldro r7, r0, #52\n');
fprintf(fid1, 'movl r18, r7\n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
fprintf(fid1,'setrl r19,#2      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');
fprintf(fid1,'//-------------- load input data stage 2 ---------------\n');
fprintf(fid1,'init start-master0,start-slave0,start-iord\n');
fprintf(fid1,'wait master0,slave0\n');
fprintf(fid1,'movl r23,r38\n');
fprintf(fid1,'add r1, r23\n');

fprintf(fid1, '__pe_and_slave:\n');
fprintf(fid1,'setr  r22, #0x252599AA // SIGN_SELC  \n');
fprintf(fid1,'setrh r23, #0xA020     // SHIFT_MODE \n');
fprintf(fid1,'setr  r24, #0x29FF557E // MMAC0\n'      );
fprintf(fid1,'setr  r25, #0x29FF557E // MMAC2\n'      );
fprintf(fid1,'setrl r26, #0x9A22     // SIGN_DET\n'   );   
fprintf(fid1,'setrh r26, #0x0123            \n'       );
fprintf(fid1,'setr  r27, #0x1       // INTEGR LENGTH\n' );
fprintf(fid1,'add r23, #0x1E       // SHIFT_VALUE\n');
fprintf(fid1,'dprc  intgnet=2,comshift=1,outlayer=0,intgnet-mode=2,outlayer-mode=1\n');

fprintf(fid1,'//--------------slave config ----------------\n');
fprintf(fid1, 'ldro r7, r0, #8\n');
fprintf(fid1, 'movl r18, r7\n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
fprintf(fid1,'setrl r19,#2      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');%
fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');%
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');

fprintf(fid1,'mnts sel=mas0,p0=mem,p1=cos\n');
fprintf(fid1,'mnts sel=mem,rd0=on,wr=on\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n'); %row = p0[128:255]; col = p1[255:0]; bias = p0[127:0]
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=cos,rd=on\n');
fprintf(fid1,'seti mnt_mode,clr=0\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3,master0\n');
fprintf(fid1,'setrl r19,#2   //P1-DATLENGTH\n');      %256bit
fprintf(fid1,'setrl r10,#8    //SADDR+TADDR\n'  );
fprintf(fid1,'setrl r11,#0     //SADDR+TADDR\n' );
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over1,eac[0000],cas[00000101]\n');

fprintf(fid1, 'ldro r2, r0, #12\n');
fprintf(fid1, 'mov r3, #1\n');
fprintf(fid1, '__fft_loop_start:\n');
fprintf(fid1, 'cmp r3, r2\n');
fprintf(fid1, 'bge __fft_last_stage_process\n');
fprintf(fid1, 'ldro r4, r0, #8\n');
fprintf(fid1, 'lsr r4, #2\n');
fprintf(fid1, 'mov r5, #1\n');
fprintf(fid1, 'lsl r5, r3\n');
fprintf(fid1, 'lsr r5, #1\n');

fprintf(fid1, 'cmp r4, r5\n');
fprintf(fid1, 'blt __r4_lt_r5\n');
fprintf(fid1, 'b __r4_ge_r5\n');

fprintf(fid1, '__r4_lt_r5:\n');
fprintf(fid1, 'mov r5, #1\n');
fprintf(fid1, 'b __set_bl_bh_end\n');

fprintf(fid1, '__r4_ge_r5:\n');
fprintf(fid1, 'mov r4, r5\n');
fprintf(fid1, 'mov r6, r3\n');
fprintf(fid1, 'add r6, #1\n');
fprintf(fid1, 'ldro r5, r0, #8\n');
fprintf(fid1, 'lsr r5, r6\n');

fprintf(fid1, '__set_bl_bh_end:\n');
fprintf(fid1, 'movl r8, r4\n');
fprintf(fid1, 'setrh r8, #0\n');
fprintf(fid1, 'movl r9, r5\n');
fprintf(fid1, 'setrh r9, #0\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'setrl r10,#1    //SADDR+TADDR\n' );
fprintf(fid1, 'movl r11, r4\n');

fprintf(fid1, 'mov r6, r3\n');
fprintf(fid1, 'and r6, #1\n');
fprintf(fid1, 'cmp r6, #1\n');
fprintf(fid1, 'beq __base_addr_config_odd\n');
fprintf(fid1, 'b __base_addr_config_even\n');

fprintf(fid1, '__base_addr_config_odd:\n');
fprintf(fid1,'setrl r20,#1024   //P10-BASEADDR\n');
fprintf(fid1,'setrh r20,#0   //P11-BASEADDR\n');
fprintf(fid1, 'b __rdlm_en_config\n');

fprintf(fid1, '__base_addr_config_even:\n');
fprintf(fid1,'setrl r20,#1536   //P10-BASEADDR\n');
fprintf(fid1,'setrh r20,#512   //P11-BASEADDR\n');

fprintf(fid1, '__rdlm_en_config:\n');
fprintf(fid1,'setrh r17,#%d    //rdlm_en\n',6+1*2^10);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');

fprintf(fid1, 'cmp r3, #1\n');
fprintf(fid1, 'beq __s_rshift_config_eq_1\n');
fprintf(fid1, 'b __s_rshift_config_ne_1\n');

fprintf(fid1, '__s_rshift_config_eq_1:\n');
fprintf(fid1, 'setrl r16,#0x0300 // S rshift 32bit\n');
fprintf(fid1, 'b __ares_mas0_sel3_rcils_0101\n');

fprintf(fid1, '__s_rshift_config_ne_1:\n');
fprintf(fid1, 'setrl r16,#0x0003 // S rshift 32bit\n');

fprintf(fid1, '__ares_mas0_sel3_rcils_0101:\n');
fprintf(fid1,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1\n');

fprintf(fid1, 'mov r6, r3\n');
fprintf(fid1, 'and r6, #1\n');
fprintf(fid1, 'cmp r6, #1\n');
fprintf(fid1, 'beq __grp_oft_addr_odd\n');
fprintf(fid1, 'b __grp_oft_addr_even\n');

fprintf(fid1, '__grp_oft_addr_odd:\n');
fprintf(fid1,'seti reg_mode,cfg=1,idx=14,val=512      //grp_oft_addr1[15: 0]\n');
fprintf(fid1,'seti reg_mode,cfg=1,idx=15,val=1536     //grp_oft_addr1[15: 0]\n');
fprintf(fid1, 'b __init_master0_pe_slave0\n');

fprintf(fid1, '__grp_oft_addr_even:\n');
fprintf(fid1,'seti reg_mode,cfg=1,idx=14,val=0      //grp_oft_addr1[15: 0]\n');
fprintf(fid1,'seti reg_mode,cfg=1,idx=15,val=1024   //grp_oft_addr1[15: 0]\n');

fprintf(fid1, '__init_master0_pe_slave0:\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait master0,slave0,pe\n');
fprintf(fid1,'movl r23,r38\n');
fprintf(fid1, 'add r1, r23\n');
fprintf(fid1,'add  r23,#0x1E\n');
fprintf(fid1,'seti reg_mode,cfg=0,idx=0\n');
fprintf(fid1, 'add r3, #1\n');
fprintf(fid1, 'b __fft_loop_start\n');

fprintf(fid1, '__fft_last_stage_process:\n');
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=cos\n');
fprintf(fid1,'mnts sel=mem,rd0=on,wr=on\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n'); %row = p0[128:255]; col = p1[255:0]; bias = p0[127:0]
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=cos,rd=on\n');
fprintf(fid1,'//------------------- pe shift -------------------\n');
fprintf(fid1, 'ldro r7, r0, #20 // mode0\n')
fprintf(fid1, 'and r7, #1\n');
fprintf(fid1, 'cmp r7, #0\n');
fprintf(fid1, 'beq __ifft_shift_config_start\n');
fprintf(fid1, 'b __ifft_shift_config_end\n');

fprintf(fid1, '__ifft_shift_config_start:\n');
fprintf(fid1, 'add r1, #0x1E\n');
fprintf(fid1, 'sub r1, r23\n');
fprintf(fid1, 'setrl r23,#0x1E\n');
fprintf(fid1, 'ldro r2, r0, #12\n');
fprintf(fid1, 'ldro r7, r0, #16\n');
fprintf(fid1, 'ldro r6, r7, #0\n');
fprintf(fid1, 'sub r2, r6\n');
fprintf(fid1, 'sub r2, r1\n');
fprintf(fid1, 'add r23, r2\n');
fprintf(fid1, 'seti reg_mode,cfg=0,idx=0\n');

fprintf(fid1,'//------------------- master0 config -------------------\n');
fprintf(fid1, '__ifft_shift_config_end:\n')
fprintf(fid1, 'ldro r2, r0, #92 // bl\n');
fprintf(fid1, 'ldro r3, r0, #96 // bh\n');
fprintf(fid1, 'movl r8, r2\n');
fprintf(fid1,'setrh r8, #0   //R+W\n');
fprintf(fid1, 'movl r9, r3\n');
fprintf(fid1,'setrh r9, #0   //R+W\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'setrl r10,#1    //SADDR+TADDR\n' );
fprintf(fid1, 'movl r11, r2\n');
fprintf(fid1,'setrl r19,#2   //P1-DATLENGTH\n');      %256bit
fprintf(fid1,'setrh r17,#%d    //rdlm_en\n',6+1*2^10);

fprintf(fid1, 'ldro r7, r0, #100\n');
fprintf(fid1, 'movl r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #104\n');
fprintf(fid1, 'movh r20, r7\n');

fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
fprintf(fid1,'setrl r10,#8    //SADDR+TADDR\n' );
fprintf(fid1,'setrl r11,#0     //SADDR+TADDR\n' );
fprintf(fid1, 'ldro r7, r0, #108\n');
fprintf(fid1, 'movh r20, r7\n');
fprintf(fid1,'setrl r20,#0   //P10-BASEADDR\n');
fprintf(fid1,'setrl r15,#12 // 0*16+3*4+0\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1\n');

fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over1,eac[0000],cas[00000101]\n');
fprintf(fid1,'setrl r16,#0x0003           \n');% S rshift 32bit
fprintf(fid1,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0\n');

fprintf(fid1,'//--------------slave config ----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1, 'ldro r7, r0, #112\n');
fprintf(fid1, 'movl r18, r7\n');
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
fprintf(fid1,'setrl r19,#2      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');

fprintf(fid1, 'ldro r7, r0, #116\n');
fprintf(fid1, 'movl r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #120\n');
fprintf(fid1, 'movh r20, r7\n');
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait master0,slave0,pe\n');

fprintf(fid1,'//================output ====================\n');
fprintf(fid1,'mnts sel=mas0,p0=mem\n');
fprintf(fid1,'mnts sel=mem,rd0=on\n');
fprintf(fid1,'mnts sel=iowr,din=m0l\n');
fprintf(fid1, 'ldro r7, r0, #124\n');
fprintf(fid1, 'movl r8, r7\n');
fprintf(fid1,'setrh r8, #0   //R+W\n');
fprintf(fid1, 'ldro r7, r0, #128\n');
fprintf(fid1, 'movl r9, r7\n');
fprintf(fid1,'setrh r9, #0   //R+W\n');

fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'setrh r17,#0x2    //rdlm_en\n');

fprintf(fid1, 'ldro r7, r0, #132\n');
fprintf(fid1, 'movl r10, r7\n');
fprintf(fid1, 'setrl r11,#0x800    //SADDR+TADDR\n')
fprintf(fid1, 'ldro r7, r0, #136\n');
fprintf(fid1, 'movl r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #140\n');
fprintf(fid1, 'movh r20, r7\n');
fprintf(fid1,'setrl r16,#0x0300           \n');% S rshift 32bit
fprintf(fid1, 'ldro r7, r0, #144\n');
fprintf(fid1, 'movl r15, r7\n');

fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over2\n');
fprintf(fid1,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_dp0,sel_data_sour4\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1,sel_data_sour4\n');

fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1, 'ldro r7, r0, #148\n');
fprintf(fid1, 'movl r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #152\n');
fprintf(fid1, 'movh r20, r7\n');
fprintf(fid1, 'ldro r7, r0, #156\n');
fprintf(fid1, 'movl r18, r7\n');
fprintf(fid1,'setrh r18,#0   //channel length high 16bit\n');
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');

fprintf(fid1, 'ldro r7, r0, #160\n');
fprintf(fid1, 'cmp r7, #1\n');
fprintf(fid1, 'beq __outband_fix_1\n');
fprintf(fid1, 'b __outband_fix_2\n');

fprintf(fid1, '__outband_fix_1:\n');
fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1, 'b __seti_mnt_mode\n');

fprintf(fid1, '__outband_fix_2:\n');
fprintf(fid1,'iowr bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1\n');

fprintf(fid1, '__seti_mnt_mode:\n');
fprintf(fid1,'seti mnt_mode,clr=1\n');
fprintf(fid1,'init start-master0,start-iowr\n');
fprintf(fid1,'wait master0,iowr\n');
fprintf(fid1, "ldro  r7, r0, #16 // total shift\n");
fprintf(fid1, 'str   r1, [r7] // total shift\n');

fprintf(fid1, 'ldro r1, r0, #164\n');
fprintf(fid1, 'cmp r1, #0\n');
fprintf(fid1, 'beq __fft_log2_even\n');
fprintf(fid1, 'b __fft_log2_odd\n');

fprintf(fid1, '__fft_log2_even:\n');
fprintf(fid1,'seti mem_mode,we=0,addr=1025\n');
fprintf(fid1, 'b __get_n_2_point_output_start\n');

fprintf(fid1, '__fft_log2_odd:\n');
fprintf(fid1,'seti mem_mode,we=0,addr=1537\n');

fprintf(fid1, '__get_n_2_point_output_start:\n')
fprintf(fid1, 'ldro r2, r0, #32 // complex_mode0\n');
fprintf(fid1, 'cmp r2, #2\n');
fprintf(fid1, 'beq __get_n_2_point_output\n')
fprintf(fid1, 'b __get_n_2_point_output_end\n');

fprintf(fid1, '__get_n_2_point_output:\n');
fprintf(fid1, 'setr r7, #0x20020004\n');
fprintf(fid1, 'ldro r6, r0, #4\n')
fprintf(fid1, 'add r7, r6\n');
fprintf(fid1, 'str r8, [r7]\n');

fprintf(fid1, '__get_n_2_point_output_end:\n')
%fprintf(fid1, 'mov   r0, #0\n');
%fprintf(fid1, 'bl    lr\n');

fprintf(fid1,'ldro r7,r0,#%d\n',0);
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');

fclose(fid1);
function memcpy_psram2share_new_param(filename, funcname)

fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
fprintf(fid1,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1, 'mov r4,r0\n');
fprintf(fid1, 'mov r5,r4\n');
fprintf(fid1, 'add r5, #20\n')

fprintf(fid1,'//-------------- connect -----------------\n');

fprintf(fid1,'ldro r7, r4, #16\n');  
fprintf(fid1,'cmp r7, #0\n'); 
fprintf(fid1,'beq #6\n');  % 0:sharememory 1:flash
fprintf(fid1,'mnts  sel=io-ahb,rd=m0p0\n');
fprintf(fid1,'mnts  sel=mas0-1,p0-iodat=ioahb\n');
fprintf(fid1,'mnts  sel=io-wr,din=m0l\n');
fprintf(fid1,'mnts  sel=p-wr,wr=iowr\n');

fprintf(fid1,'b #6\n');
fprintf(fid1,'mnts  sel=p-rd0,rd=iord0\n');
fprintf(fid1,'mnts  sel=io-rd0,inside=m0p0,outside=prd0\n');
fprintf(fid1,'mnts  sel=mas0-1,p0-iodat=iord0\n');
fprintf(fid1,'mnts  sel=io-wr,din=m0l\n');
fprintf(fid1,'mnts  sel=p-wr,wr=iowr\n');

fprintf(fid1,'//-------------- master config ---------------\n');

fprintf(fid1,'ldro r8, r5, #0\n');
fprintf(fid1,'ldro r9, r5, #4\n');
fprintf(fid1,'ldro r10, r5, #8\n');
fprintf(fid1,'ldro r12, r5, #12\n');
fprintf(fid1,'ldro r14, r5, #16\n');

fprintf(fid1,'ldro r7, r5, #20\n');  
fprintf(fid1,'cmp r7, #0\n'); 
fprintf(fid1,'beq #3\n');
fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[10010100]\n');
fprintf(fid1,'b #2\n');
fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[01011000]\n');

fprintf(fid1,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');

fprintf(fid1,'ldro r7, r5, #28\n');
fprintf(fid1,'cmp r7, #0\n'); 
fprintf(fid1,'beq #3\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
fprintf(fid1,'b #2\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');

fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour1\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'ldro r20, r5, #32\n');
fprintf(fid1,'ldro r18, r5, #36\n');
fprintf(fid1,'ldro r19, r5, #40\n');
fprintf(fid1,'ldro r21, r5, #48\n');
fprintf(fid1,'iow bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow\n');
%fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0, #0\n');
fprintf(fid1,'bl lr\n');

fclose(fid1);
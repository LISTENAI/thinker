fid1= fopen('test.s','w');

i_addr = 0x0; % address
byte = 0x1000; % 4096 bytes

fprintf(fid1,'//================================================\n');
fprintf(fid1,'//load weight\n');
fprintf(fid1,'//================================================\n');
fprintf(fid1,'//connect ----------------------------------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m1\n');
fprintf(fid1,'mnts sel=mas1,p0=iord0\n');
fprintf(fid1,'mnts sel=slv,din=m1\n');
fprintf(fid1,'mnts sel=mem,wr=on\n');
fprintf(fid1,'//master1 -----------------------------------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr  r8, #%d\n',i_addr);
fprintf(fid1,'setrl r12, #%d\n',ceil(byte/32));
fprintf(fid1,'setrl r13, #1\n');
fprintf(fid1,'setrh r13, #1\n');
fprintf(fid1,'setrl r14, #1\n');
fprintf(fid1,'ares mode=master1,io=0,idle=1,extend=0,step=32\n');
fprintf(fid1,'//slave ------------------------------------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',byte);
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
fprintf(fid1,'setrl r20,#4096   //grp_oft_addr0[15: 0]\n');
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=0\n');
fprintf(fid1,'dstm0 slave0,inband=256bit\n');
fprintf(fid1,'dstm0 slave0,outband=128bit\n');
fprintf(fid1,'//------------------------------------------------\n');
fprintf(fid1,'init start-master1,start-slave0\n');
fprintf(fid1,'wait master1,slave0\n');
fprintf(fid1,'wait non-block,master1,slave0\n');
fprintf(fid1,'//================================================\n');
fprintf(fid1,'wait interrupt\n');
fclose(fid1);
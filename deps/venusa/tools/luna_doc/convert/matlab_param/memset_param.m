function memset_param(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
o_addr    =38;
cfg_size  =131;
cfg_value =18 ;%[0:255]



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
fprintf(fid1,'rst sel=reset,hub,pecore,regtab1,regtab2,regtab3\n');

% src/dst/size/value/inbits
fprintf(fid1,'ldm  r0, {r0-r4}\n');

fprintf(fid1,'//-------------- value -----------------\n');
%fprintf(fid1,'setrl  r8,#0x%02x%02x\n',cfg_value,cfg_value);
%fprintf(fid1,'setrh  r8,#0x%02x%02x\n',cfg_value,cfg_value);

fprintf(fid1,'mov r8,r3\n');

fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=mas1,p0=reg\n');
fprintf(fid1,'mnts sel=iowr,din=m1\n');
fprintf(fid1,'//-------------- master config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r12, #%d\n',ceil(cfg_size/32));
fprintf(fid1,'mov r7,r2\n');
fprintf(fid1,'add r7,#31\n');
fprintf(fid1,'lsr r7,#5\n');
fprintf(fid1,'movl r12, r7\n');

fprintf(fid1,'setrl r13, #%d\n',1);
fprintf(fid1,'setrh r13, #%d\n',1);
fprintf(fid1,'setrl r14, #%d\n',1);

fprintf(fid1,'ares mode=master1,lut=0,reverse=0,io=0,idle=0,extend=0,step=32\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setr  r20,#%d   //address       \n',o_addr);
%fprintf(fid1,'setr  r18,#%d   //channel length\n',cfg_size);

fprintf(fid1,'mov r20,r1\n');
fprintf(fid1,'mov r18,r2\n');

fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master1,start-iowr\n');
fprintf(fid1,'wait master1,iowr\n');
%fprintf(fid1,'wait interrupt\n');

%fprintf(fid1,'mov r0, #0\n');
%fprintf(fid1,'bl lr\n');
fprintf(fid1,'mov r7,r0\n');
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');

fclose(fid1);



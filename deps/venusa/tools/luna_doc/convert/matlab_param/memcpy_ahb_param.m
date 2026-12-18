function memcpy_ahb_param(filename, funcname)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%copy data from one address to another: src in psram/flash, dst in share memory
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_addr=0;
o_addr=0;

cfg_size=60;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%fid1= fopen('../../assembler/test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
fprintf(fid1,'rst sel=reset,hub,pecore,regtab1,regtab2,regtab3\n');

% src/dst/size/value/inbits
fprintf(fid1,'ldm  r0, {r0-r4}\n');

fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=bs,rd=on\n');
fprintf(fid1,'mnts sel=iowr,din=bs\n');
fprintf(fid1,'//-------------- busrd config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setr   r8,#%d\n',i_addr);
fprintf(fid1,'mov r8,r0\n');
fprintf(fid1,'andm r8,#0x7fff\n');
%fprintf(fid1,'setr  r12,#%d\n',cfg_size);
fprintf(fid1,'setrl r13,#%d\n',1);
fprintf(fid1,'setrh r13,#%d\n',1);
fprintf(fid1,'mov r12,r2\n');
fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=0,reset=0,mode=1,en=1\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setr  r20,#%d	//address       \n',o_addr);
%fprintf(fid1,'setr  r18,#%d //channel length\n',cfg_size);
fprintf(fid1,'mov r20,r1\n');
fprintf(fid1,'mov r18,r2\n');
fprintf(fid1,'setrl r19,#1	//channel number\n');
fprintf(fid1,'iowr bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-busrd,start-iowr\n');
fprintf(fid1,'wait busrd,iowr\n');
%fprintf(fid1,'wait interrupt\n');

fprintf(fid1,'mov r7,r0\n');
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');

fclose(fid1);

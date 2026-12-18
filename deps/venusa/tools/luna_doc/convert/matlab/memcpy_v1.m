%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_addr=1;
o_addr=500;
cfg_size=257;



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%copy data from one address to another, and all data is in share memory
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fid1= fopen('../../assembler/test.s','w');
fprintf(fid1,'rst sel=reset,hub,regtab1,regtab2,regtab3\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m1\n');
fprintf(fid1,'mnts sel=mas1,p0=iord0\n');
fprintf(fid1,'mnts sel=iowr,din=m1\n');
fprintf(fid1,'//-------------- master config ---------------\n');
%fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr   r8,#%d\n',i_addr);
fprintf(fid1,'setrl r12,#%d\n',ceil(cfg_size/32));
fprintf(fid1,'setrl r13,#%d\n',1);
fprintf(fid1,'setrh r13,#%d\n',1);
fprintf(fid1,'setrl r14,#%d\n',1);
fprintf(fid1,'ares mode=master1,lut=0,reverse=0,io=0,idle=0,extend=0,step=32\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr  r20,#%d   //address       \n',o_addr);
fprintf(fid1,'setr  r18,#%d   //channel length\n',cfg_size);
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master1,start-iowr\n');
fprintf(fid1,'wait master1,iowr\n');
fprintf(fid1,'wait interrupt\n');

fclose(fid1);
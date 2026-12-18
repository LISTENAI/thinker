%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_addr=0x20000000;
o_addr=2*96*1024;

cfg_size=80662;



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fid1= fopen('test.s','w');
fprintf(fid1,'rst sel=reset,hub,regtab1,regtab2,regtab3\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=bs,rd=on\n');
fprintf(fid1,'mnts sel=iowr,din=bs\n');
fprintf(fid1,'//-------------- busrd config ---------------\n');
%fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr   r8,#%d\n',i_addr);
fprintf(fid1,'setr  r12,#%d\n',cfg_size);
fprintf(fid1,'setrl r13,#%d\n',1);
fprintf(fid1,'setrh r13,#%d\n',1);
%fprintf(fid1,'ares mode=busrd,cfg=1,ahb_param=%d\n',ahb_param);
fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=0,reset=0,mode=1,en=1\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr  r20,#%d	//address       \n',o_addr);
fprintf(fid1,'setr  r18,#%d //channel length\n',cfg_size);
fprintf(fid1,'setrl r19,#1	//channel number\n');
fprintf(fid1,'iowr bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-busrd,start-iowr\n');
fprintf(fid1,'wait busrd,iowr\n');
fprintf(fid1,'wait interrupt\n');

fclose(fid1);
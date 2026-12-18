%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_precision_dat    = 8; %lut data precion
i_precision_idx    = 32;

i_copy_band        = 256; %512 256 128
%cfg_size_dat constraints---------------------------------------------------------
%if(i_precision_idx==8)
%  cfg_size_dat  [0,255]
%else
%  cfg_size_dat  [0,1024*(1024/i_copy_band)*(64/i_precision_dat)-1]
%end
%----------------------------------------------------------------------------------
cfg_size_dat       = 1024*(1024/i_copy_band)*(64/i_precision_dat); %point num
cfg_size_idx       = 273;   %point num

i_addr_dat         = 123;
i_addr_idx         = 321;
o_addr             = 10240;



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
lut_num = 3-log2(i_copy_band/64);
lut_idx = log2(i_precision_idx)-3;
lut_dat = log2(i_precision_dat)-3;

lut_last = mod(cfg_size_idx,i_copy_band/64);

step = i_copy_band/64*i_precision_idx/8;

ou_num = cfg_size_idx * i_precision_dat/8;
iow_bw = i_copy_band/64*i_precision_dat; 



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fid1= fopen('test.s','w');
fprintf(fid1,'//================\n');
fprintf(fid1,'//load lut data\n'); 
fprintf(fid1,'//================\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m1\n');
fprintf(fid1,'mnts sel=mas1,p0=iord0\n');
fprintf(fid1,'mnts sel=slv,din=m1\n');
fprintf(fid1,'mnts sel=mem,wr=on\n');
fprintf(fid1,'//-------------- master1 config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr   r8,#%d\n',i_addr_dat);
fprintf(fid1,'setrl r12,#%d\n',ceil(cfg_size_dat*i_precision_dat/256));
fprintf(fid1,'setrl r13,#%d\n',1);
fprintf(fid1,'setrh r13,#%d\n',1);
fprintf(fid1,'setrl r14,#%d\n',1);
fprintf(fid1,'ares mode=master1,lut=0,reverse=0,io=0,idle=3,extend=0,step=32\n');
fprintf(fid1,'//--------------slave config ----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',cfg_size_dat);
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
switch(i_copy_band)
  case 256
    fprintf(fid1,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
  case 512
    fprintf(fid1,'setrh r20,#2048   //grp_oft_addr1[15: 0]\n');
    fprintf(fid1,'setrl r21,#4096   //grp_oft_addr2[15: 0]\n');
    fprintf(fid1,'setrh r21,#6144   //grp_oft_addr3[15: 0]\n');
end
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=%dbit\n',i_copy_band);
fprintf(fid1,'dstm0 slave0,mode=copy,precision=%d\n',log2(i_precision_dat/8));
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master1,start-slave0\n');
fprintf(fid1,'wait slave0\n');
fprintf(fid1,'//================\n');
fprintf(fid1,'//read index\n'); 
fprintf(fid1,'//================\n');
fprintf(fid1,'//-------------- connect -----------------\n'); 
fprintf(fid1,'mnts sel=iord,ch0=m1\n');
fprintf(fid1,'mnts sel=mas1,p0=iord0\n');
fprintf(fid1,'mnts sel=mem,lut=on\n');
fprintf(fid1,'mnts sel=iowr,din=m1\n');
fprintf(fid1,'//-------------- master config -----------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr   r8,#%d\n',i_addr_idx);
fprintf(fid1,'setrl r10,#%d\n',(lut_last*2^6)+(lut_dat*2^4)+(lut_idx*2^2)+lut_num);
fprintf(fid1,'setrl r12,#%d\n',ceil(64*cfg_size_idx/i_copy_band));
fprintf(fid1,'setrl r13,#%d\n',1);
fprintf(fid1,'setrh r13,#%d\n',1);
fprintf(fid1,'setrl r14,#%d\n',1);
fprintf(fid1,'ares mode=master1,lut=1,reverse=0,io=0,idle=0,extend=0,step=%d\n',step);
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr  r20,#%d   //address 	  \n',o_addr);
fprintf(fid1,'setr  r18,#%d   //channel length\n',ou_num);
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master1,start-iowr\n');
fprintf(fid1,'wait iowr\n');
fprintf(fid1,'wait interrupt\n');
fclose(fid1);

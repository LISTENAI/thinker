function lut_param(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_precision_dat    = 8; %lut data precion 8/16/32
i_precision_idx    = 32;%8/16/32 

i_copy_band        = 256; %512 256 128
%cfg_size_dat constraints---------------------------------------------------------
%if(i_precision_idx==8)
%  cfg_size_dat [1,256]
%else
%  cfg_size_dat [1,1024*(1024/i_copy_band)*(64/i_precision_dat)]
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
%fid1= fopen('test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);

fprintf(fid1,'rst  sel=reset,busrd,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router,iord,hub\n');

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
%fprintf(fid1,'setr   r8,#%d\n',i_addr_dat);

fprintf(fid1,'ldro r8,r0,#20\n');

%fprintf(fid1,'setrl r12,#%d\n',ceil(cfg_size_dat*i_precision_dat/256));

fprintf(fid1,'ldro r7,r0,#12 //cfg_size_dat\n');
fprintf(fid1,'ldro r6,r0,#0 //i_precision_dat\n');
fprintf(fid1,'andm r6,#0x7fff\n');
fprintf(fid1,'and r6, #0xff\n');
fprintf(fid1,'mul r7,r6\n');
fprintf(fid1,'add r7,#255\n');
fprintf(fid1,'lsr r7,#8\n');
fprintf(fid1,'movl r12,r7\n');

fprintf(fid1,'setrl r13,#%d\n',1);
fprintf(fid1,'setrh r13,#%d\n',1);
fprintf(fid1,'setrl r14,#%d\n',1);
fprintf(fid1,'ares mode=master1,lut=0,reverse=0,io=0,idle=3,extend=0,step=32\n');
fprintf(fid1,'//--------------slave config ----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',cfg_size_dat);
fprintf(fid1,'ldro r7,r0,#12 //cfg_size_dat\n');
fprintf(fid1,'movl r18,r7\n');

fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
%switch(i_copy_band)
%  case 256
%    fprintf(fid1,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
%  case 512
%    fprintf(fid1,'setrh r20,#2048   //grp_oft_addr1[15: 0]\n');
%    fprintf(fid1,'setrl r21,#4096   //grp_oft_addr2[15: 0]\n');
%    fprintf(fid1,'setrh r21,#6144   //grp_oft_addr3[15: 0]\n');
%end

fprintf(fid1,'ldro r7,r0,#8 //i_copy_band\n');
fprintf(fid1,'and r7,#0xffff\n');
fprintf(fid1,'cmp r7,#256\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
fprintf(fid1,'b #6\n');
fprintf(fid1,'cmp r7,#512\n');
fprintf(fid1,'bne #4\n');
fprintf(fid1,'setrh r20,#2048   //grp_oft_addr1[15: 0]\n');
fprintf(fid1,'setrl r21,#4096   //grp_oft_addr2[15: 0]\n');
fprintf(fid1,'setrh r21,#6144   //grp_oft_addr3[15: 0]\n');


%fprintf(fid1,'dstm0 slave0,inband=256bit,outband=%dbit\n',i_copy_band);
%fprintf(fid1,'dstm0 slave0,mode=copy,precision=%d\n',log2(i_precision_dat/8));

fprintf(fid1,'ldro r7,r0,#8 //i_copy_band\n');
fprintf(fid1,'ldro r6,r0,#0 //i_precision_dat\n');
fprintf(fid1,'andm r6,#0x7fff\n')
fprintf(fid1,'lsr r7,#16\n');
fprintf(fid1,'lsl r7,#8\n');
fprintf(fid1,'and r6,#0xff\n');
fprintf(fid1,'orr r7,r6 //(log2(i_copy_band)<<8)|(i_precision_dat)\n');

fprintf(fid1,'cmp r7,#0x0920\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=%dbit, slave0,mode=copy,precision=%d\n', 512, log2(32/8));
fprintf(fid1,'b #40\n');
fprintf(fid1,'cmp r7,#0x0910\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=%dbit, slave0,mode=copy,precision=%d\n', 512, log2(16/8));
fprintf(fid1,'b #32\n');
fprintf(fid1,'cmp r7,#0x0908\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=%dbit, slave0,mode=copy,precision=%d\n', 512, log2(8/8));
fprintf(fid1,'b #24\n');

fprintf(fid1,'cmp r7,#0x0820\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=%dbit, slave0,mode=copy,precision=%d\n', 256, log2(32/8));
fprintf(fid1,'b #20\n');
fprintf(fid1,'cmp r7,#0x0810\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=%dbit, slave0,mode=copy,precision=%d\n', 256, log2(16/8));
fprintf(fid1,'b #16\n');
fprintf(fid1,'cmp r7,#0x0808\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=%dbit, slave0,mode=copy,precision=%d\n', 256, log2(8/8));
fprintf(fid1,'b #12\n');

fprintf(fid1,'cmp r7,#0x0720\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=%dbit, slave0,mode=copy,precision=%d\n', 128, log2(32/8));
fprintf(fid1,'b #8\n');
fprintf(fid1,'cmp r7,#0x0710\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=%dbit, slave0,mode=copy,precision=%d\n', 128, log2(16/8));
fprintf(fid1,'b #4\n');
fprintf(fid1,'cmp r7,#0x0708\n');
fprintf(fid1,'bne #2\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=%dbit, slave0,mode=copy,precision=%d\n', 128, log2(8/8));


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
%fprintf(fid1,'setr   r8,#%d\n',i_addr_idx);
fprintf(fid1,'ldro r8,r0,#24 //addr_idx\n');

%lut_num = 3-log2(i_copy_band/64);  // 3 - (log2(i_copy_band) - 6) => 9 - log2(i_copy_band)
%lut_idx = log2(i_precision_idx)-3;
%lut_dat = log2(i_precision_dat)-3;
%lut_last = mod(cfg_size_idx,i_copy_band/64);
%fprintf(fid1,'setrl r10, #%d\n',(lut_last*2^6)+(lut_dat*2^4)+(lut_idx*2^2)+lut_num);

fprintf(fid1,'ldro r7,r0,#8 //i_copy_band\n');
fprintf(fid1,'lsr r7,#16\n');
fprintf(fid1,'mov r6,#9\n');
fprintf(fid1,'sub r6,r7\n');

fprintf(fid1,'orr r10,r6 //lut_num\n');


fprintf(fid1,'ldro r7,r0,#4 //i_precision_idx\n');
fprintf(fid1,'lsr r7,#16\n');
fprintf(fid1,'sub r7,#3\n');

fprintf(fid1,'lsl r7,#2\n');
fprintf(fid1,'orr r10,r7 //lut_idx\n');


fprintf(fid1,'ldro r7,r0,#0 //i_precision_dat\n');
fprintf(fid1,'andm r7,#0x7fff\n')
fprintf(fid1,'lsr r7,#16\n');
fprintf(fid1,'sub r7,#3\n');

fprintf(fid1,'lsl r7,#4\n');
fprintf(fid1,'orr r10,r7 //lut_dat\n');


fprintf(fid1,'ldro r7,r0,#8 //log2(i_copy_band)\n');
fprintf(fid1,'lsr r7,#16\n');
fprintf(fid1,'sub r7,#6\n');

fprintf(fid1,'mov r6,#1 //\n');
fprintf(fid1,'lsl r6,r7\n');
fprintf(fid1,'sub r6,#1\n');

fprintf(fid1,'ldro r5,r0,#16 //cfg_size_idx\n');
fprintf(fid1,'and r5,r6\n');

fprintf(fid1,'lsl r5,#6\n');
fprintf(fid1,'orr r10,r5 //lut_last\n');

%fprintf(fid1,'setrl r12,#%d\n',ceil(64*cfg_size_idx/i_copy_band));

fprintf(fid1,'ldro r7,r0,#16 //cfg_size_idx\n');
fprintf(fid1,'ldro r6,r0,#8 //log2(i_copy_band)\n');
fprintf(fid1,'lsr r6,#16\n');
fprintf(fid1,'sub r6,#6\n');

fprintf(fid1,'mov r5,#1\n');
fprintf(fid1,'lsl r5,r6\n');
fprintf(fid1,'sub r5,#1\n');

fprintf(fid1,'add r7,r5\n');
fprintf(fid1,'lsr r7,r6\n');

fprintf(fid1,'movl r12,r7\n');

fprintf(fid1,'setrl r13,#%d\n',1);
fprintf(fid1,'setrh r13,#%d\n',1);
fprintf(fid1,'setrl r14,#%d\n',1);

%step = i_copy_band/64*i_precision_idx/8;

fprintf(fid1,'ldro r7,r0,#8 //i_copy_band\n');
fprintf(fid1,'ldro r6,r0,#4 //i_precision_idx\n');
fprintf(fid1,'and r7,#0xffff\n');
fprintf(fid1,'and r6,#0xff\n');
fprintf(fid1,'mul r7,r6\n');
fprintf(fid1,'lsr r7,#9\n');

fprintf(fid1,'cmp r7,#32\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'ares mode=master1,lut=1,reverse=0,io=0,idle=0,extend=0,step=%d\n',32);
fprintf(fid1,'b #16\n');
fprintf(fid1,'cmp r7,#16\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'ares mode=master1,lut=1,reverse=0,io=0,idle=0,extend=0,step=%d\n',16);
fprintf(fid1,'b #12\n');
fprintf(fid1,'cmp r7,#8\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'ares mode=master1,lut=1,reverse=0,io=0,idle=0,extend=0,step=%d\n',8);
fprintf(fid1,'b #8\n');
fprintf(fid1,'cmp r7,#4\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'ares mode=master1,lut=1,reverse=0,io=0,idle=0,extend=0,step=%d\n',4);
fprintf(fid1,'b #4\n');
fprintf(fid1,'cmp r7,#2\n');
fprintf(fid1,'bne #2\n');
fprintf(fid1,'ares mode=master1,lut=1,reverse=0,io=0,idle=0,extend=0,step=%d\n',2);

%fprintf(fid1,'ares mode=master1,lut=1,reverse=0,io=0,idle=0,extend=0,step=%d\n',step);

fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setr  r20,#%d   //address 	  \n',o_addr);

fprintf(fid1,'ldro r20,r0,#28 //o_addr\n');
fprintf(fid1,'ldro r20,r0,#28 //o_addr\n');

%fprintf(fid1,'setr  r18,#%d   //channel length\n',ou_num);

%ou_num = cfg_size_idx * i_precision_dat/8;

fprintf(fid1,'ldro r7,r0,#16 //cfg_size_idx\n');
fprintf(fid1,'ldro r6,r0,#0 //i_precision_dat\n');
fprintf(fid1,'andm r6,#0x7fff\n')
fprintf(fid1,'and r6,#0xff\n');
fprintf(fid1,'mul r7,r6\n');
fprintf(fid1,'lsr r7,#3\n');
fprintf(fid1,'mov r18,r7\n');

fprintf(fid1,'setrl r19,#1    //channel number\n');

%iow_bw = i_copy_band/64*i_precision_dat;
fprintf(fid1,'ldro r7,r0,#8 //i_copy_band\n');
fprintf(fid1,'ldro r6,r0,#0 //i_precision_dat\n');
fprintf(fid1,'andm r6,#0x7fff\n')
fprintf(fid1,'and r7,#0xffff\n');
fprintf(fid1,'and r6,#0xffff\n');
fprintf(fid1,'mul r7,r6\n');
fprintf(fid1,'lsr r7,#6\n');

fprintf(fid1,'cmp r7,#256\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',256);
fprintf(fid1,'b #12\n');
fprintf(fid1,'cmp r7,#128\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',128);
fprintf(fid1,'b #8\n');
fprintf(fid1,'cmp r7,#64\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',64);
fprintf(fid1,'b #4\n');
fprintf(fid1,'cmp r7,#32\n');
fprintf(fid1,'bne #2\n');
fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',32);

%fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);

fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master1,start-iowr\n');
fprintf(fid1,'wait iowr\n');
%fprintf(fid1,'wait interrupt\n');
%fprintf(fid1,'mov r0, #0\n');
%fprintf(fid1,'bl lr\n');

fprintf(fid1,'ldro r7,r0,#%d\n',0);
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');

fclose(fid1);

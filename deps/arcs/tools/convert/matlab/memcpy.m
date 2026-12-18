i_addr=17;
o_addr=0;

cfg_size=321;

in_num = ceil(cfg_size/8);
r8_value_low = mod(in_num,256);
r9_value_low = floor(in_num/256);


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fid1= fopen('./test.s','w');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts  sel=p-rd0,rd=iord0\n');
fprintf(fid1,'mnts  sel=io-rd0,inside=m0p0,outside=prd0\n');
fprintf(fid1,'mnts  sel=mas0-1,p0-iodat=iord0\n');
fprintf(fid1,'mnts  sel=io-wr,din=m0l\n');
fprintf(fid1,'mnts  sel=p-wr,wr=iowr\n');
fprintf(fid1,'//-------------- master config ---------------\n');
fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
fprintf(fid1,'setrl r10,#8    //SADDR\n');
fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr/2^16));
%fprintf(fid1,'ares mode=master,sel=select0,chs=2,crs=0,cmc=2,ces=4\n');
fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
%fprintf(fid1,'ares mode=master,sel=select1,hes=1,elc=0,efos=0,els=0,elf=0,efcs=2\n');
fprintf(fid1,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
%fprintf(fid1,'ares mode=master,sel=select2,aps=0,hlcs=0,mos=0,eac=0,cas=1\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%fprintf(fid1,'ares mode=master,sel=select3,dsc=1\n');
fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour1\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'setrl r20,#%d //address low  16bit\n',mod(o_addr,2^16));
fprintf(fid1,'setrh r20,#%d //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid1,'setrl r18,#%d //channel length low  16bit\n',mod(cfg_size,2^16));
fprintf(fid1,'setrh r18,#%d //channel length high 16bit\n',floor(cfg_size/2^16));
fprintf(fid1,'setrl r19,#1  //channel number\n');
fprintf(fid1,'setrl r21,#0  //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0  //interval high 16bit\n');
fprintf(fid1,'iow bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow\n');
fprintf(fid1,'wait interrupt\n');

fclose(fid1);



%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_addr      = 0 ;
i_num       = 6;

o_addr      = 0   ;

act_type    = {'min','max'};% 'max'  'min'
id          = 1;

i_precision = 32;

src_sel     = 0;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
in_mask= mod (length * i_precision, 64)/8;
in_num = ceil(length * i_precision /64);
in_num_offs = mod(length*i_precision,64)/i_precision;

intval=0;

r8_value_low = mod(in_num,256)+mod(intval,256)*2^8;
r9_value_low = floor(in_num/256)+floor(intval/256)*2^8;

min_mode = strcmp(act_type,'min');



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fid1= fopen('../../assembler/test.s','w');
fprintf(fid1,'//-------------- connect -----------------\n');
if(src_sel==0)
	fprintf(fid1,'mnts sel=p-rd0,rd=iord0 \n');
	fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0 \n');
	fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0 \n');
else
	fprintf(fid1,'mnts sel=io-ahb,rd=m0p0\n');
	fprintf(fid1,'mnts sel=mas0-1,p0-iodat=ioahb\n');
end
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=io-wr,din=pe\n');
fprintf(fid1,'mnts sel=p-wr,wr=iowr\n');

fprintf(fid1,'//-------------- master config ---------------\n');
fprintf(fid1,'setrl r8, #%d   //S\n',r8_value_low);
fprintf(fid1,'setrl r9, #%d   //T\n',r9_value_low);
fprintf(fid1,'setrl r10,#8    //SADDR\n');
fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr/2^16));
fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00000100]\n');
fprintf(fid1,'ares mode=master,sel=select1,or,sel_hold,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
switch (i_precision)
	case 8
		if(min_mode==1)
			fprintf(fid1,'setrl r8,  #0x7f7f   //S\n');
			fprintf(fid1,'setrh r8,  #0x7f7f   //S\n');
		else
			fprintf(fid1,'setrl r8,  #0x8080   //S\n');
			fprintf(fid1,'setrh r8,  #0x8080   //S\n');
		end
	case 32
		if(min_mode==1)
			fprintf(fid1,'setrl r8,  #0xffff   //S\n');
			fprintf(fid1,'setrh r8,  #0x7fff   //S\n');
		else
			fprintf(fid1,'setrl r8,  #0x0000   //S\n');
			fprintf(fid1,'setrh r8,  #0x8000   //S\n');
		end
end
fprintf(fid1,'setrl r15,#0x%x000  \n',8+in_mask);
fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'setrh r23, #0x0    // SHIFT \n');
fprintf(fid1,'setrl r23, #0               \n');
switch (i_precision)
    case 8 
        fprintf(fid1,'setrl r24, #0x5540  // MMAC0 \n');
        fprintf(fid1,'setrh r24, #0x0005        \n');
        fprintf(fid1,'setrl r26, #0x%x%x44         \n',(2+floor(in_num_offs/4)),(mod(in_num_offs,4))*4);
        fprintf(fid1,'setrh r26, #0x%x400         \n' ,min_mode*8);
        fprintf(fid1,'mov   r27, #0x%x             \n',in_num-1);
        fprintf(fid1,'dprc  mmac0=1                \n');
        fprintf(fid1,'dprc  layer3-mode=0,intgnet=l3,intgnet-mode=5,outlayer=l4\n');
    case 32
        fprintf(fid1,'setrl r24, #0x3343  // MMAC0 \n');
        fprintf(fid1,'setrh r24, #0x0003        \n');
        fprintf(fid1,'setrl r26, #0x%x%x22         \n',(4+2+floor(in_num_offs/4)),(mod(in_num_offs,4))*4);
        fprintf(fid1,'setrh r26, #0x%x002         \n',min_mode*8);
        fprintf(fid1,'mov   r27, #0x%x             \n',in_num-1);
        fprintf(fid1,'dprc  mmac0=1                \n');
        fprintf(fid1,'dprc  layer3-mode=3,intgnet=l3,intgnet-mode=5,outlayer=l4\n');
end
	
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid1,'setrl r18,#%d   //channel length low  16bit\n',8);
fprintf(fid1,'setrh r18,#%d   //channel length high 16bit\n',0);
fprintf(fid1,'setrl r19,#1    //channel number\n');
fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
fprintf(fid1,'iow bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow\n');
fprintf(fid1,'wait interrupt\n');
fclose(fid1);





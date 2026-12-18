%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
i_addr = 0x0;  
o_addr = 0x0;
cfg_size = 255*1024;
in_num = ceil(cfg_size/8);
r8_value_low = mod(in_num,256);
r9_value_low = floor(in_num/256);
addr_intv = ceil(floor(in_num/256),2)*256*8 + mod(in_num,256)*8;
src_sel     = 1		;% 0:sharememory 1:flash

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fid1= fopen('test.s','w');
fprintf(fid1,'//-------------- connect -----------------\n');
if (src_sel)
    fprintf(fid1,'mnts  sel=io-ahb,rd=m0p0\n');
    fprintf(fid1,'mnts  sel=mas0-1,p0-iodat=ioahb\n');
    fprintf(fid1,'mnts  sel=io-wr,din=m0l\n');
    fprintf(fid1,'mnts  sel=p-wr,wr=iowr\n');
else
    fprintf(fid1,'mnts  sel=p-rd0,rd=iord0\n');
    fprintf(fid1,'mnts  sel=io-rd0,inside=m0p0,outside=prd0\n');
    fprintf(fid1,'mnts  sel=mas0-1,p0-iodat=iord0\n');
    fprintf(fid1,'mnts  sel=io-wr,din=m0l\n');
    fprintf(fid1,'mnts  sel=p-wr,wr=iowr\n');
end 
fprintf(fid1,'//-------------- master config ---------------\n');
fprintf(fid1,'setrl r8, #%d   //S\n',mod(in_num,256));
fprintf(fid1,'setrl r9, #%d   //T\n',ceil(floor(in_num/256,)2));
fprintf(fid1,'setrh r8, #%d   //S\n',2);
if((mod(addr_intv,65536) > 32767))
        fprintf(fid1,'setrh r9, #%d   //T\n',1);
else
        %%fprintf(fid1,'setrh r9, #%d   //T\n',floor(in_num/2^15));
        fprintf(fid1,'setrh r9, #%d   //T\n',0);
end
fprintf(fid1,'setrl r10,#8    //SADDR\n');
if(addr_intv <= 16383)
        fprintf(fid1,'setrh r10,#%d   //SADDR\n',mod(addr_intv,256)*256);
        fprintf(fid1,'setrh r12,#%d   //SADDR\n',floor(addr_intv/256)*256);
else 
        fprintf(fid1,'setrh r10,#%d   //SADDR\n',mod(addr_intv,256)*2^8 + floor(addr_intv/65536));
        if((mod(addr_intv,65536) > 32767))
                fprintf(fid1,'setrh r12,#%d   //SADDR\n',floor(mod(addr_intv,65536)/256)*2^8 + 1);
        else
                fprintf(fid1,'setrh r12,#%d   //SADDR\n',floor(mod(addr_intv,65536)/256)*2^8);
        end
end
fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr/2^16));
if(addr_intv <= 16383)
        fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[10010100]\n');
else 
        fprintf(fid1,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[01011000]\n');
end
fprintf(fid1,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
if(addr_intv <= 16383)
        fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
else
        fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
end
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
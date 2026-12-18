%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
loop   =0;
sim_cnt=1;

i_addr    =  0x00000000;
o_addr    =  0x0000c000;

precision = 32;%support 8bit and 32bit

row       = 121;
col       = 7;

i_inv = col*precision/8;
o_inv = row*precision/8;



i_addr_inv = i_inv*2;

%%%%%%%%%%%%%%%%%%%%%%% generate luna config file %%%%%%%%%%%%%%%%%%%%%%%%%%
fid2= fopen('test.s','w');
fprintf(fid2,'//===========\n');
fprintf(fid2,'//Load Matrix\n');
fprintf(fid2,'//===========\n');
fprintf(fid2,'//------------- memory config ------------\n');
fprintf(fid2,'memc  mode=1,access=1,grp0=1,grp1=1,grp2=1,grp3=1\n');
fprintf(fid2,'//-------------- connect -----------------\n');
fprintf(fid2,'mnts sel=p-rd0,rd=iord0\n');
fprintf(fid2,'mnts sel=io-rd0,inside=m0p0,outside=prd0\n');
fprintf(fid2,'mnts sel=mas0-1,p0-iodat=iord0\n');
fprintf(fid2,'mnts sel=p-rd1,rd=iord1\n');
fprintf(fid2,'mnts sel=io-rd1,inside=m0p1,outside=prd1\n');
fprintf(fid2,'mnts sel=mas0-2,p1-iodat=iord1\n');
fprintf(fid2,'mnts sel=slv0,din=m0l,mode=2\n');
fprintf(fid2,'mnts sel=grp0,lmwr=s0_0\n');
fprintf(fid2,'mnts sel=grp1,lmwr=s0_1\n');
fprintf(fid2,'mnts sel=grp2,lmwr=s0_2\n');
fprintf(fid2,'mnts sel=grp3,lmwr=s0_3\n');
fprintf(fid2,'//-------------- master config ---------------\n');
fprintf(fid2,'setrl r8, #%d   //S\n',  mod(ceil(col*precision/64),256));
fprintf(fid2,'setrh r8, #%d   //S\n',  mod(ceil(row/2),256));
fprintf(fid2,'setrl r9, #%d   //T\n',floor(ceil(col*precision/64)/256));
if(mod(i_addr_inv,65536) > 32767)
        fprintf(fid2,'setrh r9, #%d   //T\n',1);
else
        fprintf(fid2,'setrh r9, #%d   //T\n',floor(ceil(row/2)/256));
end
if (i_addr_inv <= 16383) 
        fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[10010100]\n');
else 
        fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00010100]\n');
end 
fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid2,'setrl r10,#8    //SADDR\n');
if(i_addr_inv <= 16383)
        fprintf(fid2,'setrh r10,#%d   //SADDR\n',  mod(i_inv*2,256)*256);
        fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(i_inv*2/256)*256);
else
        fprintf(fid2,'setrh r10,#%d   //SADDR\n',  mod(i_addr_inv,256)*2^8 + floor(i_addr_inv/65536));
        if(mod(i_addr_inv,65536) > 32767)
                fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_addr_inv,65536)/256)*2^8 + 1);
        else
                fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_addr_inv,65536)/256)*2^8);
        end
end
fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',  mod(i_addr,2^16));
fprintf(fid2,'setrh r14,#%d                \n',floor(i_addr/2^16));
if(i_addr_inv <= 16383)
        fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
else
        fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
end
fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',  mod(i_addr+i_inv,2^16));
fprintf(fid2,'setrh r14,#%d                \n',floor((i_addr+i_inv)/2^16));
if(i_addr_inv <= 16383)
        fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0010],cas[00001101]\n');
else
        fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0010],cas[00001101]\n');
end
if(precision==8)
    fprintf(fid2,'setrl r15,#%d                \n',3*16+0*4+1);
else
    fprintf(fid2,'setrl r15,#%d                \n',1*16+0*4+2);
end
fprintf(fid2,'ares mode=master,sel=select3,sel_data_sour4\n');
fprintf(fid2,'//-------------- slave config ----------------\n');
fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',2*col);
fprintf(fid2,'setrh r18,#0      //W[31:16]\n');
fprintf(fid2,'setrl r19,#1      //H[15: 0]\n');
fprintf(fid2,'setrh r19,#0      //H[31:16]\n');
fprintf(fid2,'setrl r20,#%d     //C[15: 0]\n',ceil(row/2));
fprintf(fid2,'setrh r20,#0      //C[31:16]\n');
fprintf(fid2,'setrl r21,#0      //lm_base_addr\n');
fprintf(fid2,'setrh r21,#0      //pool stride\n');
fprintf(fid2,'dstm0 slave0,inband=128bit\n');
fprintf(fid2,'dstm0 slave0,outband=128bit\n');
fprintf(fid2,'dstm0 slave0,blk=0\n');
switch(precision)
  case 8
    fprintf(fid2,'dstm0 slave0,mode=rotate\n');
    fprintf(fid2,'dstm0 slave0,precision=0\n');
  case 32
    fprintf(fid2,'dstm0 slave0,mode=normal\n');
    fprintf(fid2,'dstm0 slave0,precision=2\n');
end
fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0\n');
fprintf(fid2,'wait slave0\n');
fprintf(fid2,'//=============\n');
fprintf(fid2,'//Output Matrix\n');
fprintf(fid2,'//=============\n');
fprintf(fid2,'//------------------ connect --------------------\n');
fprintf(fid2,'mnts sel=mas0-0,mode=2\n');
fprintf(fid2,'mnts sel=mas0-1,p0-lmdat0=grp0,p0-lmdat1=grp1,p0-lmdat2=grp2,p0-lmdat3=grp3\n');
fprintf(fid2,'mnts sel=grp0,lmrd=m0p0_0\n');
fprintf(fid2,'mnts sel=grp1,lmrd=m0p0_1\n');
fprintf(fid2,'mnts sel=grp2,lmrd=m0p0_2\n');
fprintf(fid2,'mnts sel=grp3,lmrd=m0p0_3\n');
fprintf(fid2,'mnts sel=io-wr,din=m0l\n');
fprintf(fid2,'mnts sel=p-wr,wr=iowr\n');
fprintf(fid2,'//---------------- master config ----------------\n');
fprintf(fid2,'setrl r8, #%d   //S\n',  mod(ceil(row/64*precision),256)+4*256);
fprintf(fid2,'setrh r8, #%d   //S\n',  mod(ceil(col/2),256));
fprintf(fid2,'setrl r9, #%d   //T\n',floor(ceil(row/64*precision)/256));
fprintf(fid2,'setrh r9, #%d   //T\n',floor(ceil(col/2)/256));
fprintf(fid2,'setrl r18, #0\n');   % fix 2*2048 timeout 
fprintf(fid2,'ares mode=master,sel=select0,chs[0000],sel_row0,cmc[0010],ces[00000000]\n');
fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
if(precision==8)
    fprintf(fid2,'setrl r10,#1    //SADDR\n');
    fprintf(fid2,'setrh r10,#%d   //SADDR\n',  mod(ceil(row/8),256));
    fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(ceil(row/8)/256));
    fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',0);
    fprintf(fid2,'setrh r14,#%d                \n',0);
    fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
end
if(precision==32)
    fprintf(fid2,'setrl r10,#%d   //SADDR\n',  mod(ceil(col/2),256));
    fprintf(fid2,'setrh r10,#1    //SADDR\n');
    fprintf(fid2,'setrl r12,#%d   //SADDR\n',floor(ceil(col/2)/256));
    fprintf(fid2,'setrh r12,#0    //SADDR\n');
    fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',0);
    fprintf(fid2,'setrh r14,#%d                \n',0);
    fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
end


if(precision==8)
   fprintf(fid2,'setrl r15,#%d                \n',3+1*2^2);
   fprintf(fid2,'setrl r16,#%d                 \n',3*2^8);
else
   fprintf(fid2,'setrl r15,#0                 \n');
end
fprintf(fid2,'ares mode=master,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour5,sel_dp0,dcl1\n');
fprintf(fid2,'//----------------- iow config ------------------\n');
fprintf(fid2,'setrl r20,#%d     //address low  16bit\n',mod(o_addr,2^16)  );
fprintf(fid2,'setrh r20,#%d     //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid2,'setrl r18,#%d     //channel length low  16bit\n',mod(row*precision/8,2^16)  );
fprintf(fid2,'setrh r18,#%d     //channel length high 16bit\n',floor(row*precision/8/2^16));
fprintf(fid2,'setrl r19,#%d     //channel number\n',mod(col,2^16)  );
fprintf(fid2,'setrh r19,#%d     //channel number\n',floor(col/2^16));
fprintf(fid2,'setrl r21,#%d     //interval low  16bit\n',mod(o_inv,2^16));
fprintf(fid2,'setrh r21,#%d     //interval high 16bit\n',floor(o_inv/2^16));
fprintf(fid2,'iow bw=64bit,ch3=0,ch2=0,ch1=1,ch0=1\n');
fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0\n');
fprintf(fid2,'wait iow\n');
fprintf(fid2,'wait interrupt\n');
fclose(fid2);

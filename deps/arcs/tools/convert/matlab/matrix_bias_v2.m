%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_addr_m0   = 0x0000;
i_addr_m1   = 0x0000;

i_bias_addr	= 0x0000;

o_addr      = 0x0000;

M           = 32;
N           = 256;
L           = 64;

i_precision = 8; %8/16/32
%i_interval0= N*i_precision/8;
i_interval0 = 256;
%i_interval1= L*i_precision/8;
i_interval1 = 128;

o_precision = 8 ; %6/16/32
%o_interval = L*o_precision/8;
o_interval = 128;

if(o_interval<L*o_precision/8)
    error('wrong o_interval\n');
end

%o_rshift    = 20;
o_rshift    = 0;
m0_bit4_en  = 1;
m1_bit4_en = 0;
bias_en = 1;
m0_in_flash = 1;
m1_in_flash = 0;
bias_in_flash = 1;
%%%%%%%%%%%%%%%%%%%%%
switch(o_precision)
    case 8
        ou_type=0;
        outlayer_mode=3;
       %if(i_precision==32)
       %    outlayer_mode=4;
       %else
       %    outlayer_mode=3;
       %end
    case 16
        ou_type=1;
        outlayer_mode=2;
    case 32
        ou_type=2;
        outlayer_mode=1;
end

switch(i_precision)
  case 8
      s_cnt = ceil(N/8);
      if(N>8)
          t_cnt = 0;
      else
          t_cnt = 1;
      end
      r_cnt = ceil(L/4);
      h_cnt = ceil(M/2);
      r_addr= ceil(N/8);
      h_addr= ceil(N/8);
      s_rota= 3;
      h_rota= 2;
      dp_w  = 0;
      dp_c  = 1;
      dp_h  = 2;
      mmac  = hex2dec('0000');
      bs_l  = 5;
      bs_r  = 3;
      shift = o_rshift;
      shift_mode=3;
      in_type=3;
      split  =1;
      intgr_l=ceil(N/8);
      dprol = 2;
      dpror = 2;
      addtr= 0;
      outlay_merge=1;
  case 16
      s_cnt = ceil(N/2);
      if(N>2)
          t_cnt = 0;
      else
          t_cnt = 1;
      end
      r_cnt = ceil(L/4);
      h_cnt = ceil(M/4);
      r_addr= ceil(N/2);
      h_addr= ceil(N/2);
      s_rota= 2;%log2(2*16/8);
      h_rota= 3;%log2(4*16/8);
      dp_w  = 2;
      dp_c  = 0;
      dp_h  = 3;
      mmac  = hex2dec('1101');
      bs_l  = 0 ;
      bs_r  = 2;
      shift = o_rshift;
      shift_mode=3;
      in_type=3;
      split  =1;
      intgr_l=ceil(N/4);
      dprol= 3;
      dpror= 3;
      addtr= 0;
      outlay_merge=1;
   case 32
      %s_cnt = ceil(N/2);
      s_cnt = N;
      if(N>2)
          t_cnt = 0;
      else
          t_cnt = 1;
      end
     
      r_cnt = ceil(L/2);
      h_cnt = ceil(M/2);
      %r_addr= ceil(N/2);
      r_addr= N;
      %h_addr= ceil(N/2);
      h_addr= N;
      s_rota= 3;%log2(2*32/8);
      h_rota= 3;%log2(2*32/8);
      dp_w  = 3;
      dp_c  = 0;
      dp_h  = 3;
      mmac  = hex2dec('2202');
      bs_l  = 1;
      bs_r  = 0;
      shift = o_rshift;
      shift_mode=3;
      in_type=3;
      split  =0;
      intgr_l=ceil(N/1);
      dprol= 3;
      dpror= 3;
      addtr= 0;
     %if(o_precision==8)
     %    outlay_merge=1;
     %else
     %    outlay_merge=0;
     %end
      outlay_merge=0;

end

switch(i_precision)
   case 8
        p0_rota = 768;
        p1_rota = 4;
   case 16
        p0_rota = 768;
        p1_rota = 4;
   case 32
        p0_rota = 0;
        p1_rota = 3;
end

%%%%  recombine cnt0,cnt1,cnt2,cnt3 max value  %%%%

r8_value_low = mod(ceil(N*i_precision/64),256)+mod(0,256)*2^8;
r8_value_hig = mod(M,256)+mod(0,256)*2^8;
r9_value_low = floor(ceil(N*i_precision/64)/256)+floor(0/256)*2^8;
r9_value_hig = floor(M/256)+floor(0/256)*2^8;



%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%
fid2= fopen('test.s','w');
fprintf(fid2,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid2,'//================\n');
fprintf(fid2,'//load left matrix\n'); 
fprintf(fid2,'//================\n');
fprintf(fid2,'//------------- memory config ------------\n');
fprintf(fid2,'memc  mode=1,access=1,grp0=1,grp1=1\n');
fprintf(fid2,'//-------------- connect -----------------\n');
if(m0_in_flash==1)
	fprintf(fid2,'mnts sel=io-ahb,rd=m0p0\n');
	fprintf(fid2,'mnts sel=mas0-1,p0-iodat=ioahb\n');
else
	fprintf(fid2,'mnts sel=io-rd0,inside=m0p0,outside=prd0\n');
	fprintf(fid2,'mnts sel=p-rd0,rd=iord0\n');
	fprintf(fid2,'mnts sel=mas0-1,p0-iodat=iord0\n');
end

fprintf(fid2,'mnts sel=grp0,lmwr=s0_0\n');
fprintf(fid2,'mnts sel=grp1,lmwr=s0_1\n');
if(i_precision==32)
	fprintf(fid2,'mnts sel=slv0,din=m0l,mode=1\n');
else
	fprintf(fid2,'mnts sel=slv0,din=m0l\n');
end
fprintf(fid2,'//--------------slave config ----------------\n');
fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',N);
fprintf(fid2,'setrh r18,#0      //W[31:16]\n');
fprintf(fid2,'setrl r19,#1      //H[15: 0]\n');
fprintf(fid2,'setrh r19,#0      //H[31:16]\n');
fprintf(fid2,'setrl r20,#%d     //C[15: 0]\n',M);
fprintf(fid2,'setrh r20,#0      //C[31:16]\n');
fprintf(fid2,'setrl r21,#0      //lm_base_addr\n');
fprintf(fid2,'setrh r21,#0      //pool stride\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,format=1\n');
fprintf(fid2,'dstm0 slave0,inband=64bit\n');
switch(i_precision)
    case 8
    	fprintf(fid2,'dstm0 slave0,blk=1\n');
        fprintf(fid2,'dstm0 slave0,precision=0\n');
		fprintf(fid2,'dstm0 slave0,outband=128bit\n');
    case 16
		fprintf(fid2,'dstm0 slave0,blk=1\n');
        fprintf(fid2,'dstm0 slave0,precision=1\n');
		fprintf(fid2,'dstm0 slave0,outband=128bit\n');
    case 32
    	fprintf(fid2,'dstm0 slave0,blk=0\n');
        fprintf(fid2,'dstm0 slave0,precision=2\n');
		fprintf(fid2,'dstm0 slave0,outband=64bit\n');
end
fprintf(fid2,'//-------------- master config ---------------\n');
fprintf(fid2,'setrl r8, #%d   //S\n',r8_value_low);
fprintf(fid2,'setrh r8, #%d   //S\n',r8_value_hig);
fprintf(fid2,'setrl r9, #%d   //T\n',r9_value_low);
if(((mod(i_interval0,65536) > 32767) & (~m0_bit4_en)) || ((mod(i_interval0/2,65536) > 32767) & m0_bit4_en))
        fprintf(fid2,'setrh r9, #%d   //T\n',1);
else
        fprintf(fid2,'setrh r9, #%d   //T\n',r9_value_hig);
end
if(i_interval0 <=16383 & (~m0_bit4_en) || i_interval0/2 <= 16383 & m0_bit4_en )
        fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[10010100]\n');
else
        fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00010100]\n');
end
fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
if(m0_bit4_en)
    fprintf(fid2,'setrl r10,#4   //SADDR\n');
    if(i_interval0/2 <= 16383)
            fprintf(fid2,'setrh r10,#%d   //SADDR\n',mod(i_interval0/2,256)*256);
            fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(i_interval0/2/256)*256);
    else
            fprintf(fid2,'setrh r10,#%d   //SADDR\n',mod(i_interval0/2,256)*2^8 + floor(i_interval0/2/65536));
            if(mod(i_interval0/2,65536) > 32767)
                    fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_interval0/2,65536)/256)*2^8 + 1);
            else
                    fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_interval0/2,65536)/256)*2^8);
            end
    end
else
    fprintf(fid2,'setrl r10,#8   //SADDR\n');
    if(i_interval0 <= 16383)
            fprintf(fid2,'setrh r10,#%d   //SADDR\n',mod(i_interval0,256)*256);
            fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(i_interval0/256)*256);
    else
            fprintf(fid2,'setrh r10,#%d   //SADDR\n',mod(i_interval0,256)*2^8 + floor(i_interval0/65536));
            if(mod(i_interval0,65536) > 32767)
                    fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_interval0,65536)/256)*2^8 + 1);
            else
                    fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_interval0,65536)/256)*2^8);
            end
    end
end
fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr_m0,2^16));
fprintf(fid2,'setrh r14,#%d                \n',floor(i_addr_m0/2^16));
if(((i_interval0 > 16383) & (~m0_bit4_en)) || ((i_interval0/2 > 16383) & m0_bit4_en))
        fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over3,eac[0010],cas[00001101]\n');
else
        fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
end
if(m0_bit4_en)
        fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over8,eac[0000],cas[00000001]\n');
else 
        fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
end
fprintf(fid2,'ares mode=master,sel=select3,sel_data_sour1\n');
fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0\n');
fprintf(fid2,'wait slave0\n');



fprintf(fid2,'//=================\n');
fprintf(fid2,'//load right matrix\n');
fprintf(fid2,'//=================\n');
fprintf(fid2,'//------------- memory config ------------\n');
fprintf(fid2,'memc  mode=1,access=1,grp2=1,grp3=1,grp4=1,grp5=1\n');
fprintf(fid2,'//-------------- connect -----------------\n');
if(m1_in_flash==1)
	fprintf(fid2,'mnts sel=io-ahb,rd=m0p0\n');
	fprintf(fid2,'mnts sel=mas0-1,p0-iodat=ioahb\n');
else
	fprintf(fid2,'mnts sel=p-rd1,rd=iord1\n');
	fprintf(fid2,'mnts sel=io-rd1,inside=m0p0,outside=prd1\n');
	fprintf(fid2,'mnts sel=mas0-1,p0-iodat=iord1\n');
end
fprintf(fid2,'mnts sel=grp2,lmwr=s0_0\n');
fprintf(fid2,'mnts sel=grp3,lmwr=s0_1\n');
fprintf(fid2,'mnts sel=grp4,lmwr=s0_2\n');
fprintf(fid2,'mnts sel=grp5,lmwr=s0_3\n');
switch(i_precision)
    case 8
		fprintf(fid2,'mnts sel=slv0,din=m0l\n');
    case 16
		fprintf(fid2,'mnts sel=slv0,din=m0l,mode=2\n');
    case 32
		fprintf(fid2,'mnts sel=slv0,din=m0l,mode=1\n');
end

fprintf(fid2,'//--------------slave config ----------------\n');
fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',L);
fprintf(fid2,'setrh r18,#0      //W[31:16]\n');
fprintf(fid2,'setrl r19,#1      //H[15: 0]\n');
fprintf(fid2,'setrh r19,#0      //H[31:16]\n');
fprintf(fid2,'setrl r20,#%d     //C[15: 0]\n',N);
fprintf(fid2,'setrh r20,#0      //C[31:16]\n');
fprintf(fid2,'setrl r21,#0      //lm_base_addr\n');
fprintf(fid2,'setrh r21,#0      //pool stride\n');
fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,precision=0\n');
fprintf(fid2,'dstm0 slave0,inband=64bit\n');
switch(i_precision)
    case 8
        fprintf(fid2,'dstm0 slave0,blk=0\n');
        fprintf(fid2,'dstm0 slave0,precision=0\n');
        fprintf(fid2,'dstm0 slave0,outband=256bit\n');
    case 16
        fprintf(fid2,'dstm0 slave0,blk=0\n');
        fprintf(fid2,'dstm0 slave0,precision=1\n');
        fprintf(fid2,'dstm0 slave0,outband=128bit\n');
    case 32
        fprintf(fid2,'dstm0 slave0,blk=1\n');
        fprintf(fid2,'dstm0 slave0,precision=2\n');
        fprintf(fid2,'dstm0 slave0,outband=64bit\n');
end
fprintf(fid2,'//-------------- master config ---------------\n');
fprintf(fid2,'setrl r8, #%d   //S\n',mod(ceil(L*i_precision/64),256));
fprintf(fid2,'setrh r8, #%d   //S\n',mod(N,256));
fprintf(fid2,'setrl r9, #%d   //T\n',floor(ceil(L*i_precision/64)/256));
if(((mod(i_interval1/2,65536) > 32767) & m1_bit4_en) || ((mod(i_interval1,65536) > 32767) & (~m1_bit4_en)))
        fprintf(fid2,'setrh r9, #%d   //T\n',1);
else
        fprintf(fid2,'setrh r9, #%d   //T\n',floor(N/256));
end
if(i_interval1 <= 16383 & (~m1_bit4_en)) || (i_interval1/2 <= 16383 & (m1_bit4_en))
    fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[10010100]\n');
else 
    fprintf(fid2,'ares mode=master,sel=select0,chs[0010],sel_row0,cmc[0010],ces[00010100]\n');
end
fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
if(m1_bit4_en)
    fprintf(fid2,'setrl r10,#4   //SADDR\n');
    if(i_interval1/2 <= 16383)
            fprintf(fid2,'setrh r10,#%d   //SADDR\n',mod(i_interval1/2,256)*256);
            fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(i_interval1/2/256)*256);
    else
            fprintf(fid2,'setrh r10,#%d   //SADDR\n',mod(i_interval1/2,256)*2^8 + floor(i_interval1/2/65536));
            if(mod(i_interval1/2,65536) > 32767)
                    fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_interval1/2,65536)/256)*2^8 + 1);
            else
                    fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_interval1/2,65536)/256)*2^8);
            end
    end
else
    fprintf(fid2,'setrl r10,#8   //SADDR\n');
    if(i_interval1 <= 16383)
            fprintf(fid2,'setrh r10,#%d   //SADDR\n',mod(i_interval1,256)*256);
            fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(i_interval1/256)*256);
    else
            fprintf(fid2,'setrh r10,#%d   //SADDR\n',mod(i_interval1,256)*2^8 + floor(i_interval1/65536));
            if(mod(i_interval1,65536) > 32767)
                    fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_interval1,65536)/256)*2^8 + 1);
            else
                    fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_interval1,65536)/256)*2^8);
            end
    end
end

fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr_m1,2^16));
fprintf(fid2,'setrh r14,#%d                \n',floor(i_addr_m1/2^16));
if(((i_interval1 > 16383) & (~m1_bit4_en)) || ((i_interval1/2 > 16383) & m1_bit4_en) )
        fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over3,eac[0010],cas[00001101]\n');
else
        fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
end
if(m1_bit4_en)
    fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over8,eac[0000],cas[00000001]\n');
else 
	fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
end
fprintf(fid2,'ares mode=master,sel=select3,sel_data_sour1\n');
fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0\n');
fprintf(fid2,'wait slave0\n');





fprintf(fid2,'//==========\n');
fprintf(fid2,'//caculation\n');
fprintf(fid2,'//==========\n');
fprintf(fid2,'//----------------- memory config ---------------\n');
fprintf(fid2,'memc  mode=1,access=1,grp0=1,grp1=1,grp2=1,grp3=1,grp4=1,grp5=1\n');
fprintf(fid2,'//------------------ connect --------------------\n');

if (bias_en)
if (bias_in_flash)
    %bias in flash-------------------------------
    fprintf(fid2,'mnts sel=io-ahb,rd=3\n');
    fprintf(fid2,'mnts sel=pe,row=m0h,col=m0l\n');
    fprintf(fid2,'mnts sel=io-wr,din=pe\n');
    fprintf(fid2,'mnts sel=p-wr,wr=iowr\n');
    fprintf(fid2,'mnts sel=mas0-1,p0-iodat=ioahb,p0-lmdat0=grp2,p0-lmdat1=grp3,p0-lmdat2=grp4,p0-lmdat3=grp5\n');
    %--------------------------------------------
else 
    %bias in share memory
    fprintf(fid2,'mnts sel=p-rd0,rd=iord0\n');
    fprintf(fid2,'mnts sel=io-rd0,inside=3,outside=prd0\n');
    %fprintf(fid2,'mnts sel=p-rd1,rd=iord1\n');
    %fprintf(fid2,'mnts sel=io-rd1,inside=3,outside=prd1\n');

    fprintf(fid2,'mnts sel=pe,row=m0h,col=m0l\n');
    fprintf(fid2,'mnts sel=io-wr,din=pe\n');
    fprintf(fid2,'mnts sel=p-wr,wr=iowr\n');
    fprintf(fid2,'mnts sel=mas0-1,p0-iodat=iord0,p0-lmdat0=grp2,p0-lmdat1=grp3,p0-lmdat2=grp4,p0-lmdat3=grp5\n');
    %-------------------------------------------------------
end
else 

fprintf(fid2,'mnts sel=pe,row=m0h,col=m0l\n');
fprintf(fid2,'mnts sel=io-wr,din=pe\n');
fprintf(fid2,'mnts sel=p-wr,wr=iowr\n');
fprintf(fid2,'mnts sel=mas0-1,p0-lmdat0=grp2,p0-lmdat1=grp3,p0-lmdat2=grp4,p0-lmdat3=grp5\n');

end 

%fprintf(fid2,'mnts sel=mas0-2,p1-iodat=iord1,p1-lmdat0=grp0,p1-lmdat1=grp1\n');
fprintf(fid2,'mnts sel=mas0-2,p1-lmdat0=grp0,p1-lmdat1=grp1\n');

fprintf(fid2,'mnts sel=grp0,lmrd=m0p1_0\n');
fprintf(fid2,'mnts sel=grp1,lmrd=m0p1_1\n');
fprintf(fid2,'mnts sel=grp2,lmrd=m0p0_0\n');
fprintf(fid2,'mnts sel=grp3,lmrd=m0p0_1\n');
fprintf(fid2,'mnts sel=grp4,lmrd=m0p0_2\n');
fprintf(fid2,'mnts sel=grp5,lmrd=m0p0_3\n');
if(i_precision==32) 
	fprintf(fid2,'mnts sel=mas0-0,mode0=1,mode1=1\n');
end



fprintf(fid2,'//-------------- master config ---------------\n');
fprintf(fid2,'setrl r8, #%d   //S+T\n',mod(s_cnt,256)+mod(t_cnt,256)*256);
if (bias_en)
    fprintf(fid2,'setrh r8, #%d   //R+W\n',mod(r_cnt,256)+16*256);
else
    fprintf(fid2,'setrh r8, #%d   //R+W\n',mod(r_cnt,256)+16*256); 
end 
fprintf(fid2,'setrl r9, #%d   //S+T\n',floor(s_cnt/256)+floor(t_cnt/256)*256);
fprintf(fid2,'setrh r9,#%d    //\n',floor(r_cnt/256));
fprintf(fid2,'ares mode=master,sel=select0,chs[0000],sel_row0,cmc[1010],ces[00000000]\n');
fprintf(fid2,'setrl r8, #%d   //S+T\n',mod(h_cnt,256)+0*256);
fprintf(fid2,'setrh r8, #%d   //R+W\n',mod(0,256)+0*256);
fprintf(fid2,'setrl r9, #%d   //S+T\n',floor(h_cnt/256)+0*256);
fprintf(fid2,'setrh r9,#%d    //\n',0);
fprintf(fid2,'ares mode=master,sel=select0,chs[0000],sel_row1,cmc[0000],ces[00000000]\n');
if (bias_en)
    fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour1,sel_en_line0,elf[0000],efcs[00001010]\n'); 
else
    fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00001010]\n');
end 
fprintf(fid2,'setrl r10,#1    //SADDR+TADDR\n');
fprintf(fid2,'setrh r10,#%d   //RADDR+WADDR\n',mod(r_addr,256));
fprintf(fid2,'setrl r11,#%d   //HADDR+CADDR\n',0);
fprintf(fid2,'setrh r11,#%d   //HADDR+CADDR\n',0);
fprintf(fid2,'setrl r12,#%d   //HADDR+CADDR\n',0);
fprintf(fid2,'setrh r12,#%d   //HADDR+CADDR\n',floor(r_addr/256)+0*2^8);
fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',mod(0,2^16));
fprintf(fid2,'setrh r14,#%d                \n',floor(0/2^16));
fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over4,eac[0000],cas[00010101]\n');
fprintf(fid2,'setrh r10,#%d   //RADDR+WADDR\n',0);
fprintf(fid2,'setrl r11,#%d   //HADDR+CADDR\n',mod(h_addr,256));
fprintf(fid2,'setrh r11,#%d   //HADDR+CADDR\n',0);
fprintf(fid2,'setrl r12,#%d   //HADDR+CADDR\n',0);
fprintf(fid2,'setrh r12,#%d   //HADDR+CADDR\n',0);
fprintf(fid2,'setrl r13,#%d   //HADDR+CADDR\n',floor(h_addr/256));
fprintf(fid2,'setrh r13,#%d   //HADDR+CADDR\n',0);

if (bias_en)
    fprintf(fid2,'setrl r17,#%d                \n',2^13);
    fprintf(fid2,'setrh r17,#%d                \n',2*2^6);%bias cnt selc
end

fprintf(fid2,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00010101]\n');
fprintf(fid2,'setrl r15,#%d                \n',dp_w*16+dp_h*4+dp_c);
fprintf(fid2,'setrl r16,#%d            \n',p0_rota);% R rshift 32bit
switch(i_precision)
      case 8
              fprintf(fid2,'ares mode=master,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour5,sel_dp0,dcl2\n');
      case 16
              fprintf(fid2,'ares mode=master,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour5,sel_dp0,dcl2\n');
      case 32
              fprintf(fid2,'ares mode=master,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour5,sel_dp0,dcl0\n');
end

fprintf(fid2,'setrl r15,#%d                \n',0);
fprintf(fid2,'setrl r16,#%d            \n',p1_rota);% S rshift 64bit

%%%%%%%%%%%%%%%%%%%%  bias here

switch(i_precision)
      case 8
              fprintf(fid2,'ares mode=master,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour5,sel_dp1,dcl1\n');
      case 16
              fprintf(fid2,'ares mode=master,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour5,sel_dp1,dcl1\n');
      case 32
              fprintf(fid2,'ares mode=master,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour5,sel_dp1,dcl0\n');
end
%%%%%%%%%%%%%%%%%%%%  bias here
if (bias_en)
    fprintf(fid2,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_bias_addr,2^16));
    fprintf(fid2,'setrh r14,#%d                \n',floor(i_bias_addr/2^16));
end


fprintf(fid2,'//---------------- pe config -----------------\n');
fprintf(fid2,'setrl r24, #0x%x   // MMAC\n',mmac);
fprintf(fid2,'setrh r23, #0x%x   // MMAC\n',shift);
fprintf(fid2,'setrl r26, #0x%x%x%x\n',(shift_mode*2^6),bs_r,bs_l);    
fprintf(fid2,'setrh r26, #0x%x%x%x%x\n',outlay_merge,(split*4+addtr),ou_type,in_type);
fprintf(fid2,'setrl r27, #%d    // integr length\n',intgr_l-1);
fprintf(fid2,'setrh r27, #0     // integr length\n');
fprintf(fid2,'dprc  mmac0=1\n');
if(i_precision==32)
    fprintf(fid2,'dprc  addtree=l3,intgnet=l5,comshift=l4,outlayer=l6,intgnet-mode=2,outlayer-mode=%d,layer3-mode=1\n',outlayer_mode);
else
    fprintf(fid2,'dprc  intgnet=l3,comshift=l4,outlayer=l6,intgnet-mode=1,outlayer-mode=%d\n',outlayer_mode);
end


fprintf(fid2,'//---------------- iow config -----------------\n');
fprintf(fid2,'setrl r20,#%d     //address low  16bit\n',mod(o_addr,2^16)  );
fprintf(fid2,'setrh r20,#%d     //address high 16bit\n',floor(o_addr/2^16));
fprintf(fid2,'setrl r18,#%d     //channel length low  16bit\n',mod(L*o_precision/8,2^16)  );
fprintf(fid2,'setrh r18,#%d     //channel length high 16bit\n',floor(L*o_precision/8/2^16));
fprintf(fid2,'setrl r19,#%d     //channel number\n',mod(M,2^16)  );
fprintf(fid2,'setrh r19,#%d     //channel number\n',floor(M/2^16));
fprintf(fid2,'setrl r21,#%d     //interval low  16bit\n',mod(o_interval,2^16));
fprintf(fid2,'setrh r21,#%d     //interval high 16bit\n',floor(o_interval/2^16));
if(i_precision==32)
    switch(o_precision)
        case 8
            fprintf(fid2,'iow bw=16bit,ch3=0,ch2=0,ch1=1,ch0=1\n');
        case 16
            fprintf(fid2,'iow bw=32bit,ch3=0,ch2=0,ch1=1,ch0=1\n');
        case 32
            fprintf(fid2,'iow bw=64bit,ch3=0,ch2=0,ch1=1,ch0=1\n');
    end
else
    switch(o_precision)
        case 8
            fprintf(fid2,'iow bw=32bit,ch3=0,ch2=0,ch1=1,ch0=1\n');
        case 16
            fprintf(fid2,'iow bw=64bit,ch3=0,ch2=0,ch1=1,ch0=1\n');
        case 32
            fprintf(fid2,'iow bw=128bit,ch3=0,ch2=0,ch1=1,ch0=1\n');
    end
end
fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0\n');
fprintf(fid2,'wait iow\n');
fprintf(fid2,'wait interrupt\n');
fclose(fid2);

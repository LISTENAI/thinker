mode      = {'hcw','chw','cwh'};
id        = 1;
  
i_addr    =  0;
o_addr    =  0;

precision = 32;

w         = 15;
h         = 9;
c         = 23;
%%%%%%%%%%%%%%%%%%%%%%% generate luna config file %%%%%%%%%%%%%%%%%%%%%%%%%%
switch mode{id}
    case 'wch'
        wwr= w ;
        hhr= c ;
        ccr= h ;
        inv0 = ceil(w*precision/8);
        inv1 = ceil(w*c*precision/8);
        smode= 'normal';
        
        wcnt0= h;
        wcnt2= w*c;
        wcnt4= 1;
        wstr2= h;
        wstr4= 0;
    case 'hwc'
        wwr= w ;
        hhr= c;
        ccr= h ;
        inv0 = ceil(w*h*precision/8);
        inv1 = ceil(w*precision/8);
        smode= 'rotate';
        
        wcnt0= h;
        wcnt2= w*c;
        wcnt4= 1;
        wstr2= h;
        wstr4= 0;
    case 'hcw'
        wwr= w ;
        hhr= c*h;
        ccr= 1 ;
        inv0 = ceil(w*precision/8);
        inv1 = 0;
        smode= 'rotate';
        
        wcnt0= c*h;
        wcnt2= w;
        wcnt4= 1;
        wstr2= c*h;
        wstr4= 0;
        
    case 'chw'
        wwr= w ;
        hhr= c;
        ccr= h ;
        inv0 = ceil(w*h*precision/8);
        inv1 = ceil(w*precision/8);
        smode= 'rotate';
        
        wcnt0= c*h;
        wcnt2= w;
        wcnt4= 1;
        wstr2= c*h;
        wstr4= 0;
    case 'cwh'
        wwr= w*h ;
        hhr= c;
        ccr= 1 ;
        inv0 = ceil(w*h*precision/8);
        inv1 = 0;
        smode= 'rotate';
        
        wcnt0= c;
        wcnt2= w*h;
        wcnt4= 1;
        wstr2= c;
        wstr4= 0;
        
end

//////////////////////////////////////////////////////////////////////////////

offset  = 0;  
i_addr_offset    = offset; offset += 4;
o_addr_ofset    =  offset; offset += 4;
precision_offset = offset; offset += 4;
w_offset         = offset; offset += 4;
h_offset         = offset; offset += 4;
c_offset         = offset; offset += 4;

wwr_offset    = offset; offset += 4;
hhr_offset    = offset; offset += 4;
ccr_offset    = offset; offset += 4;
inv0_offset    = offset; offset += 4;
inv1_offset    = offset; offset += 4;
smode_offset    = offset; offset += 4;

wcnt0_offset    = offset; offset += 4;
wcnt2_offset    = offset; offset += 4;
wcnt4_offset    = offset; offset += 4;
wstr2_offset    = offset; offset += 4;
wstr4_offset    = offset; offset += 4;

//////////////////////////////////////////////////////////////////////////////

fid2= fopen('../../assembler/test.s','w');
fprintf(fid2,'//================\n');
fprintf(fid2,'//load matrix\n'); 
fprintf(fid2,'//================\n');
fprintf(fid2,'rst sel=reset,hub,pecore,regtab1,regtab2,regtab3\n');
fprintf(fid2,'//-------------- connect -----------------\n');
fprintf(fid2,'mnts sel=iord,ch0=m1\n');
fprintf(fid2,'mnts sel=mas1,p0=iord0\n');
fprintf(fid2,'mnts sel=slv,din=m1\n');
fprintf(fid2,'mnts sel=mem,wr=on\n');
fprintf(fid2,'//-------------- busrd/master config ---------------\n');
%fprintf(fid2,'setr  r8,  #%d\n',i_addr);
%fprintf(fid2,'setr  r9,  #%d\n',inv0);
%fprintf(fid2,'setr  r10,  #%d\n',inv1);
%fprintf(fid2,'setrl r12, #%d\n',ceil(wwr*precision/256));
%fprintf(fid2,'setrl r13, #%d\n',hhr);
%fprintf(fid2,'setrh r13, #%d \n',ccr);

fprintf(fid2,'ldo r8,r0,#%d\n', i_addr_offset);
fprintf(fid2,'ldo r9,r0,#%d\n', inv0_offset);

fprintf(fid2,'setrl r14, #1\n');
fprintf(fid2,'ares mode=master1,io=0,idle=0,extend=0,step=32\n');

fprintf(fid2,'//--------------slave config ----------------\n');
switch precision
    case 32
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',wwr);
        fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');
        fprintf(fid2,'setrl r19,#%d     //C[15: 0]\n',hhr*ccr);
        fprintf(fid2,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
        fprintf(fid2,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
        fprintf(fid2,'dstm0 slave0,mode=%s,blk=1,format=0\n',smode);
        fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
        fprintf(fid2,'dstm0 slave0,precision=2\n');
    case 16
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',ww);
        fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');
        fprintf(fid2,'setrl r19,#%d     //C[15: 0]\n',hh);
        fprintf(fid2,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
        fprintf(fid2,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
        fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n');
        fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
        fprintf(fid2,'dstm0 slave0,precision=1\n');
    case 8
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',ww);
        fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');
        fprintf(fid2,'setrl r19,#%d     //C[15: 0]\n',hh);
        fprintf(fid2,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
        fprintf(fid2,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
        fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n');
        fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
        fprintf(fid2,'dstm0 slave0,precision=0\n');
        
end


fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master1,start-slave0\n');
fprintf(fid2,'wait master1,slave0\n');


fprintf(fid2,'//=============\n');
fprintf(fid2,'//Output Matrix\n');
fprintf(fid2,'//=============\n');
fprintf(fid2,'//-------------- connect -----------------\n');
fprintf(fid2,'mnts sel=mas0,p0=mem\n');
fprintf(fid2,'mnts sel=mem,rd0=on\n');
fprintf(fid2,'mnts sel=iowr,din=m0l\n');
% 
fprintf(fid2,'//---------------- master config ----------------\n');
switch precision
    case 32
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'setrl r8, #%d   //S+T\n',ceil(wcnt0/2));  %cnt-0
        fprintf(fid2,'setrh r8, #%d   //S+T\n',8);  %cnt-0
        fprintf(fid2,'setrl r9, #%d   //S+T\n',ceil(wcnt2/4));  %cnt-2
        fprintf(fid2,'setrl r10,#1   //S+T\n');  %cnt-2
        fprintf(fid2,'setrl r11,#%d   //S+T\n',ceil(wstr2/2));
        fprintf(fid2,'setrl r12,#%d   //S+T\n',ceil(wstr4/2));
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
        fprintf(fid2,'setrl r8, #%d   //S+T\n',wcnt4);  %cnt-4
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row1,cmc[00000000],ces[00]\n');
        fprintf(fid1,'setrl r15,#%d                \n',0*2^4+0*2^2+3*2^0); %conj%
        fprintf(fid1,'setrl r16,#0x0300           \n');% S rshift 32bit
        fprintf(fid1,'setrh r17,#0x2    //rdlm_en\n');
        fprintf(fid1,'setrl r19,#0x2    \n');
        fprintf(fid1,'setrl r20,#0       //grp_oft_addr0[15: 0]\n');%
        fprintf(fid1,'setrh r20,#4096    //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over4,eac[0000],cas[00010101]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0001],sel_counter_line1,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp1,dcl0\n');
    case 16
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'setrl r8, #%d   //S+T\n',ceil(hh/4));  %cnt-0
        fprintf(fid2,'setrh r8, #%d   //S+T\n',8);  %cnt-0
        fprintf(fid2,'setrl r9, #%d   //S+T\n',ceil(ww/4));  %cnt-2
        fprintf(fid2,'setrl r10,#1   //S+T\n');  %cnt-2
        fprintf(fid2,'setrl r11,#%d   //S+T\n',ceil(hh/4));
        fprintf(fid1,'setrl r15,#%d                \n',0*2^4+1*2^2+2*2^0); %conj%
        fprintf(fid1,'setrl r16,#0x0200           \n');% S rshift 32bit
        fprintf(fid1,'setrh r17,#0x2    //rdlm_en\n');
        fprintf(fid1,'setrl r19,#0x2    \n');
        fprintf(fid1,'setrl r20,#0       //grp_oft_addr0[15: 0]\n');%
        fprintf(fid1,'setrh r20,#4096    //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
        fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp1,dcl0\n');
    case 8
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'setrl r8, #%d   //S+T\n',ceil(hh/4));  %cnt-0
        fprintf(fid2,'setrh r8, #%d   //S+T\n',8);  %cnt-0
        fprintf(fid2,'setrl r9, #2   //S+T\n');  %cnt-2
        fprintf(fid2,'setrl r10,#1   //S+T\n');  %cnt-2
        fprintf(fid2,'setrl r11,#0   //S+T\n');
        fprintf(fid2,'setrl r12,#%d   //S+T\n',ceil(hh/4));
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
        fprintf(fid2,'setrl r8, #%d   //S+T\n',ceil(ww/8));  %cnt-4
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row1,cmc[00000000],ces[00]\n');
        fprintf(fid1,'setrl r15,#%d                \n',1*2^4+1*2^2+1*2^0); %conj%
        fprintf(fid1,'setrl r16,#0x0100           \n');% S rshift 32bit
        fprintf(fid1,'setrh r16,#0x0002           \n');% S rshift 32bit
        fprintf(fid1,'setrh r17,#0x2    //rdlm_en\n');
        fprintf(fid1,'setrl r19,#0x2    \n');
        fprintf(fid1,'setrl r20,#0       //grp_oft_addr0[15: 0]\n');%
        fprintf(fid1,'setrh r20,#4096    //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over4,eac[0000],cas[00010101]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0001],sel_counter_line1,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp1,dcl0\n');
end
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr r20,#%d   //address low  16bit\n',o_addr);
fprintf(fid1,'setr r18,#%d   //channel length low  16bit\n',wcnt0*precision/8);
fprintf(fid1,'setrl r19,#%d   //channel number\n',wcnt2*wcnt4);
fprintf(fid1,'setr r21,#%d    //interval\n',wcnt0*precision/8);
if (precision==8)
    fprintf(fid1,'iowr bw=%dbit,ch3=1,ch2=1,ch1=1,ch0=1\n',32);
else
    fprintf(fid1,'iowr bw=%dbit,ch3=1,ch2=1,ch1=1,ch0=1\n',64);
end
fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0,start-iowr\n');
fprintf(fid2,'wait master0,iowr\n');
fprintf(fid2,'wait interrupt\n');
fclose(fid2);

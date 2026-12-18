%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
loop   =0;
sim_cnt=1;

i_addr    =  0;
o_addr    =  2*96*1024;

precision = 8;%support 8bit 16bit and 32bit

row       =157;
col       =414;

i_inv = col*precision/8;
o_inv = row*precision/8;


%%%%%%%%%%%%%%%%%%%%%%% generate luna config file %%%%%%%%%%%%%%%%%%%%%%%%%%
fid2= fopen('test.s','w');
fprintf(fid2,'//================\n');
fprintf(fid2,'//load matrix\n'); 
fprintf(fid2,'//================\n');
fprintf(fid2,'//-------------- connect -----------------\n');
fprintf(fid2,'mnts sel=iord,ch0=m1\n');
fprintf(fid2,'mnts sel=mas1,p0=iord0\n');
fprintf(fid2,'mnts sel=slv,din=m1\n');
fprintf(fid2,'mnts sel=mem,wr=on\n');
fprintf(fid2,'//-------------- busrd/master config ---------------\n');
fprintf(fid2,'rst sel=reset,hub,pecore,regtab1,regtab2,regtab3\n');
fprintf(fid2,'setr  r8,  #%d\n',i_addr);
fprintf(fid2,'setr  r9,  #%d\n',i_inv);
fprintf(fid2,'setrl r12, #%d\n',ceil(col*precision/256));
fprintf(fid2,'setrl r13, #%d\n',row);
fprintf(fid2,'setrh r13, #1 \n');
fprintf(fid2,'setrl r14, #1\n');
fprintf(fid2,'setrl r14, #1\n');
fprintf(fid2,'ares mode=master1,io=0,idle=0,extend=0,step=32\n');


fprintf(fid2,'//--------------slave config ----------------\n');
switch precision
    case 32
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',col);
        fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');
        fprintf(fid2,'setrl r19,#%d     //C[15: 0]\n',row);
        fprintf(fid2,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
        fprintf(fid2,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
        fprintf(fid2,'dstm0 slave0,mode=rotate,blk=1,format=0\n');
        fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
        fprintf(fid2,'dstm0 slave0,precision=2\n');
    case 16
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',col);
        fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');
        fprintf(fid2,'setrl r19,#%d     //C[15: 0]\n',row);
        fprintf(fid2,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
        fprintf(fid2,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
        fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n');
        fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
        fprintf(fid2,'dstm0 slave0,precision=1\n');
    case 8
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',col);
        fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');
        fprintf(fid2,'setrl r19,#%d     //C[15: 0]\n',row);
        fprintf(fid2,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
        fprintf(fid2,'setrh r20,#4096   //grp_oft_addr1[15: 0]\n');
        fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n');
        fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
        fprintf(fid2,'dstm0 slave0,precision=0\n');
        
end

fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master1,start-slave0\n');
fprintf(fid2,'wait master1,slave0\n');

%%%%%  precision=8 load data again with offset 4bytes 
if(precision==8)
    fprintf(fid2,'//-------------- connect -----------------\n');
    fprintf(fid2,'mnts sel=iord,ch0=m1\n');
    fprintf(fid2,'mnts sel=mas1,p0=iord0\n');
    fprintf(fid2,'mnts sel=slv,din=m1\n');
    fprintf(fid2,'mnts sel=mem,wr=on\n');
    fprintf(fid2,'//-------------- busrd/master config ---------------\n');
    fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
    fprintf(fid2,'setr  r8,  #%d\n',i_addr+4);
    fprintf(fid2,'setr  r9,  #%d\n',i_inv);
    
    fprintf(fid2,'setrl r13, #%d\n',row);
    fprintf(fid2,'setrh r13, #1 \n');
    fprintf(fid2,'setrl r14, #1\n');
    fprintf(fid2,'setrl r14, #1\n');
    fprintf(fid2,'setrl r12, #%d\n',ceil(col*precision/256));
    fprintf(fid2,'ares mode=master1,io=0,idle=0,extend=0,step=32\n');
    
    
    fprintf(fid2,'//--------------slave config ----------------\n');
  
    fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
    fprintf(fid2,'setrl r18,#%d     //W[15: 0]\n',col);
    fprintf(fid2,'setrh r18,#1      //H[15: 0]\n');
    fprintf(fid2,'setrl r19,#%d     //C[15: 0]\n',row);
    fprintf(fid2,'setrl r20,#2048    //grp_oft_addr0[15: 0]\n');
    fprintf(fid2,'setrh r20,#6144    //grp_oft_addr1[15: 0]\n');
    fprintf(fid2,'dstm0 slave0,mode=rotate,blk=0,format=0\n');
    fprintf(fid2,'dstm0 slave0,inband=256bit,outband=256bit\n');
    fprintf(fid2,'dstm0 slave0,precision=0\n');
           
    fprintf(fid2,'//--------------------------------------------\n');
    fprintf(fid2,'init start-master1,start-slave0\n');
    fprintf(fid2,'wait master1,slave0\n');
end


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
        fprintf(fid2,'setrl r8, #%d   //S+T\n',ceil(row/2));  %cnt-0
        fprintf(fid2,'setrh r8, #%d   //S+T\n',8);  %cnt-0
        fprintf(fid2,'setrl r9, #%d   //S+T\n',ceil(col/4));  %cnt-2
        fprintf(fid2,'setrl r10,#1   //S+T\n');  %cnt-2
        fprintf(fid2,'setrl r11,#%d   //S+T\n',ceil(row/2));
        %fprintf(fid2,'setrh r9, #%d   //R+W\n',0);     %cnt-3
        fprintf(fid2,'setrl r15,#%d                \n',0*2^4+0*2^2+3*2^0); %conj%
        fprintf(fid2,'setrl r16,#0x0300           \n');% S rshift 32bit
        fprintf(fid2,'setrh r17,#0x2    //rdlm_en\n');
        fprintf(fid2,'setrl r19,#0x2    \n');
        fprintf(fid2,'setrl r20,#0       //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'setrh r20,#4096    //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
        fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp1,dcl0\n');
    case 16
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'setrl r8, #%d   //S+T\n',ceil(row/4));  %cnt-0
        fprintf(fid2,'setrh r8, #%d   //S+T\n',8);  %cnt-0
        fprintf(fid2,'setrl r9, #%d   //S+T\n',ceil(col/4));  %cnt-2
        fprintf(fid2,'setrl r10,#1   //S+T\n');  %cnt-2
        fprintf(fid2,'setrl r11,#%d   //S+T\n',ceil(row/4));
        fprintf(fid2,'setrl r15,#%d                \n',0*2^4+1*2^2+2*2^0); %conj%
        fprintf(fid2,'setrl r16,#0x0200           \n');% S rshift 32bit
        fprintf(fid2,'setrh r17,#0x2    //rdlm_en\n');
        fprintf(fid2,'setrl r19,#0x2    \n');
        fprintf(fid2,'setrl r20,#0       //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'setrh r20,#4096    //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
        fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp1,dcl0\n');
    case 8
        fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
        fprintf(fid2,'setrl r8, #%d   //S+T\n',ceil(row/4));  %cnt-0
        fprintf(fid2,'setrh r8, #%d   //S+T\n',8);  %cnt-0
        fprintf(fid2,'setrl r9, #2   //S+T\n');  %cnt-2
        fprintf(fid2,'setrl r10,#1   //S+T\n');  %cnt-0
        fprintf(fid2,'setrl r11,#2048   //S+T\n');  %cnt-2
        fprintf(fid2,'setrl r12,#%d   //S+T\n',ceil(row/4));
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
        fprintf(fid2,'setrl r8, #%d   //S+T\n',ceil(col/8));  %cnt-4
        fprintf(fid2,'ares mode=master0,sel=select0,chs[0000],sel_row1,cmc[00000000],ces[00]\n');
        fprintf(fid2,'setrl r15,#%d                \n',1*2^4+1*2^2+1*2^0); %conj%
        fprintf(fid2,'setrh r16,#0x0002           \n');% S rshift 32bit
        fprintf(fid2,'setrh r17,#0x2    //rdlm_en\n');
        fprintf(fid2,'setrl r19,#0x2    \n');
        fprintf(fid2,'setrl r20,#0       //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'setrh r20,#4096    //grp_oft_addr0[15: 0]\n');%
        fprintf(fid2,'ares mode=master0,sel=select1,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over4,eac[0000],cas[00010101]\n');
        fprintf(fid2,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000101]\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0001],sel_counter_line1,sel_data_sour4,sel_dp0,dcl0\n');
        fprintf(fid2,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp1,dcl0\n');
end
fprintf(fid2,'//-------------- iowr config -----------------\n');
fprintf(fid2,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid2,'setr r20,#%d   //address low  16bit\n',o_addr);
fprintf(fid2,'setr r18,#%d   //channel length low  16bit\n',row*precision/8);
fprintf(fid2,'setrl r19,#%d   //channel number\n',col);
fprintf(fid2,'setr r21,#%d    //interval\n',o_inv);
if (precision==8)
    fprintf(fid2,'iowr bw=%dbit,ch3=1,ch2=1,ch1=1,ch0=1\n',32);
else
    fprintf(fid2,'iowr bw=%dbit,ch3=1,ch2=1,ch1=1,ch0=1\n',64);
end
fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0,start-iowr\n');
fprintf(fid2,'wait master0,iowr\n');
fprintf(fid2,'wait interrupt\n');
fclose(fid2);


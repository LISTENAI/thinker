%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_addr    =  0x0000;
o_addr    =  0xc000;

precision = 32;%8/32


h         = 34;
w         = 76;12daklj
c         = 7;


loop_num      = c; 
i_inv     = w*precision/8; 
o_inv     = w*c*precision/8; 
i_addr_inc = w*h*precision/8;  
o_addr_inc = w*precision/8; 

fid2= fopen('test.s','w');
fprintf(fid2,'rst sel=reset,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router\n');

%-------------------loop_control----------------------
fprintf(fid2,'movl r22,#%d\n',mod(i_addr,2^16));
fprintf(fid2,'movh r22,#%d\n',floor(i_addr/2^16));

fprintf(fid2,'movl r5,#%d\n',mod(i_addr+i_inv,2^16));
fprintf(fid2,'movh r5,#%d\n',floor((i_addr+i_inv)/2^16));

fprintf(fid2,'movl r23,#%d\n',mod(i_addr_inc,2^16));
fprintf(fid2,'movh r23,#%d\n',floor(i_addr_inc/2^16));

fprintf(fid2,'movl r24,#%d\n',mod(o_addr,2^16));
fprintf(fid2,'movh r24,#%d\n',floor(o_addr/2^16));

fprintf(fid2,'movl r6,#%d\n',mod(o_addr_inc,2^16));
fprintf(fid2,'movh r6,#%d\n',floor(o_addr_inc/2^16));

fprintf(fid2,'mov r26,#%d\n',loop_num                );
fprintf(fid2,'__loop_start:\n'                        );
%-----------------------------------------------------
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
fprintf(fid2,'mnts sel=io-wr,din=m0l\n');
fprintf(fid2,'mnts sel=p-wr,wr=iowr\n');

fprintf(fid2,'//-------------- master config ---------------\n');
fprintf(fid2,'setrl r8, #%d   //S\n',mod(ceil(w*precision/64),256) + 6*256);  %TODO
fprintf(fid2,'setrh r8, #%d   //T\n',mod(ceil(h),256));
fprintf(fid2,'setrl r9, #%d   //W\n',floor(ceil(w*precision/64)/256));
fprintf(fid2,'setrh r9, #%d   //W\n',floor(ceil(h)/256));
if (i_inv <= 16383)
    fprintf(fid2,'ares mode=master,sel=select0,chs[0000],sel_row0,cmc[0010],ces[10010100]\n');  
else 
    fprintf(fid2,'ares mode=master,sel=select0,chs[0000],sel_row0,cmc[0010],ces[00010100]\n');  
end 
fprintf(fid2,'ares mode=master,sel=select1,sel_hold,or,en_from_sour0,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid2,'setrl r10,#8    //SADDR\n');
if (i_inv <= 16383)
    fprintf(fid2,'setrh r10,#%d   //SADDR\n',  mod(i_inv,256)*256);
    fprintf(fid2,'setrl r12,#%d   //SADDR\n',0);
    fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(i_inv/256)*256);
else 
    fprintf(fid2,'setrh r10,#%d   //SADDR\n',  mod(i_inv,256)*2^8 + floor(i_inv/65536));
    fprintf(fid2,'setrl r12,#%d   //SADDR\n',0);
    if(mod(i_inv,65536) > 32767)
            fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_inv,65536)/256)*2^8 + 1);
    else
            fprintf(fid2,'setrh r12,#%d   //SADDR\n',floor(mod(i_inv,65536)/256)*2^8);
    end 
end

%fprintf(fid2,'setrl r14,#%d     //o_addr\n',mod(i_addr,2^16)  );
%fprintf(fid2,'setrh r14,#%d     //o_addr\n',floor(i_addr/2^16));
fprintf(fid2,'mov r14,r22\n');
fprintf(fid2,'setrl r18,#0  //fix iow and master r18\n');  
fprintf(fid2,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00001101]\n');
fprintf(fid2,'setrl r15,#%d                \n',0);
fprintf(fid2,'ares mode=master,sel=select3,sel_data_sour1,sel_dp0,dcl2\n');

fprintf(fid2,'//----------------- iow config ------------------\n');
%fprintf(fid2,'setrl r20,#%d     //o_addr\n',mod(o_addr,2^16)  );
%fprintf(fid2,'setrh r20,#%d     //o_addr\n',floor(o_addr/2^16));
fprintf(fid2,'mov r20,r24\n');
fprintf(fid2,'setrl r18,#%d     //channel length low  16bit\n',mod(w*precision/8,2^16));
fprintf(fid2,'setrh r18,#%d     //channel length high 16bit\n',floor(w*precision/8/2^16));
fprintf(fid2,'setrl r19,#%d     //channel number\n',mod(h,2^16)  );
fprintf(fid2,'setrh r19,#%d     //channel number\n',floor(h/2^16));

fprintf(fid2,'setrl r21,#%d     //interval low  16bit\n',mod(o_inv,2^16));
fprintf(fid2,'setrh r21,#%d     //interval high 16bit\n',floor(o_inv/2^16));
fprintf(fid2,'iow bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');

fprintf(fid2,'//--------------------------------------------\n');
fprintf(fid2,'init start-master0\n');
fprintf(fid2,'wait iow\n');

%-----------------------------loop_control-----------------------------------
fprintf(fid2,'cmp r26,#1\n');
fprintf(fid2,'beq __loop_end\n');
fprintf(fid2,'add r22,r23\n');
fprintf(fid2,'add r5,r23\n');
fprintf(fid2,'add r24,r6\n');
fprintf(fid2,'sub r26,#1\n');
fprintf(fid2,'b __loop_start\n');
fprintf(fid2,'__loop_end:\n');
%----------------------------------------------------------------------------

fprintf(fid2,'wait interrupt\n');
fclose(fid2);

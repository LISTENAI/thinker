function vector_sum_v3(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
i_precision    = 8;
o_precision    = 8;
i_addr_p0      = 0;
i_addr_p1      = 0;
o_addr         = 20000;
cfg_shift_type = 0;
cfg_shift      = 1;
cfg_size       = 18688;

cfg_check_type = {'vector_dot','vector_sum'};
id=2;

case_name      = cfg_check_type{id};

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
intval=0;

com_shift = cfg_shift+64*cfg_shift_type;

switch(i_precision)
    case  8
        sign_mode   = 0;
        phase_mode  = 0;
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('0000');
        mmac0       = hex2dec('000F');
        mmac1       = hex2dec('000F');
        mmac2       = hex2dec('000F');
        mmac3       = hex2dec('000F');
        cnt_t       = 0; 
    case 16
        sign_mode   = 1;
        phase_mode  = 1;
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('0404');
        mmac0       = hex2dec('0C5A');
        mmac1       = hex2dec('01C3');
        mmac2       = hex2dec('0C5A');
        mmac3       = hex2dec('01C3');
        cnt_t       = 1; 
    case 32
        sign_mode   = 2;
        phase_mode  = 1;
        sign_selc   = hex2dec('0000');
        mlpx_selc   = hex2dec('2525');
        mmac0       = hex2dec('557E');
        mmac1       = hex2dec('29FF');
        mmac2       = hex2dec('557E');
        mmac3       = hex2dec('29FF');
        cnt_t       = 1; 
end

if(strcmp(cfg_check_type,'vector_dot'))
    inband   = 128;
    inband_w = 0;
    aux_mode = 0;
else
    inband   = 256;
    inband_w = 1;
    aux_mode = 3;
end
in_num      = ceil(cfg_size * i_precision /inband);    
in_mask     =  mod(cfg_size * i_precision, inband)/8;
integr_len  = ceil(cfg_size * i_precision /512)-1;
block_num   =floor(cfg_size * i_precision /512);
group_num   = ceil(cfg_size * i_precision /32);
if(block_num>=1)
    adder_stage = 15; 
else
    adder_stage = group_num-1; 
end

%%%%  recombine cnt0,cnt1,cnt2,cnt3 max value  %%%%
%r8_value_low  = mod(in_num,256)+mod(intval,256)*2^8;
%r9_value_low  = floor(in_num/256)+floor(intval/256)*2^8;
cnt0_value = in_num;
cnt1_value = intval;

%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%
%fid1= fopen('../../assembler/test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
%fprintf(fid1,'rst sel=reset,master0,pecore,regtab0,regtab1,regtab2,regtab3,iowr,router\n');
fprintf(fid1,'rst sel=reset,master0,pecore,hub,regtab1,regtab2,regtab3\n');
% src1/scale_a/src2/scale_b/dst/size/(in_dtype,ou_dtype,shift,api_type)
fprintf(fid1,'ldm  r0, {r0-r6}\n');
fprintf(fid1,'mov r1, r5 \n');
fprintf(fid1,'lsr r1, #8 \n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0x01 \n');
fprintf(fid1,'beq #5 \n');
fprintf(fid1,'cmp r7, #0x02 \n');
fprintf(fid1,'beq #5 \n');
fprintf(fid1,'lsl r1, #5 \n');
fprintf(fid1,'b #4 \n');
fprintf(fid1,'lsl r1, #3 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'lsl r1, #4 \n');%r1:cfg_size*i_precision
fprintf(fid1,'mov r3, r6 \n');
fprintf(fid1,'and r3, #0xFF00 \n');%r3:api_type

fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p1\n');
%if(strcmp(cfg_check_type,'vector_sum'))
%        fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
%else
%        fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=iord1\n');
%end
fprintf(fid1,'cmp r3, #0x100 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=iord1\n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'mnts sel=mas0,p0=iord0\n');

fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');

fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
%fprintf(fid1,'setrh r8, #%d   //S\n',cnt1_value);
%if(strcmp(cfg_check_type,'vector_dot'))
%    fprintf(fid1,'setrl r10,#16    //SADDR\n');
%    fprintf(fid1,'setrh r17,#%d           \n',1*2^13);
%else
%    fprintf(fid1,'setrl r10,#32    //SADDR\n');
%end
fprintf(fid1,'setrh r8, #0 \n');
fprintf(fid1,'mov r7, r1 \n');
fprintf(fid1,'cmp r3, #0x0 \n');
fprintf(fid1,'beq #5 \n');
fprintf(fid1,'add r7, #255 \n');
fprintf(fid1,'lsr r7, #8 \n');
fprintf(fid1,'setrl r10, #32 \n');
fprintf(fid1,'b #5 \n');
fprintf(fid1,'add r7, #127 \n');
fprintf(fid1,'lsr r7, #7 \n');
fprintf(fid1,'setrl r10, #16 \n');
fprintf(fid1,'setrh r17, #8192 \n');
fprintf(fid1,'movl r8, r7 \n');

%fprintf(fid1,'setr  r20,#%d   //P0-BASEADDR\n',i_addr_p0);
fprintf(fid1,'mov r20, r0 \n');
fprintf(fid1,'andm r20, #0x7fff\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%if(strcmp(cfg_check_type,'vector_dot'))
%    fprintf(fid1,'setrl r10,#16   //SADDR\n');
%    fprintf(fid1,'setr  r20,#%d   //P1-BASEADDR\n',i_addr_p1);

%    fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%end
%fprintf(fid1,'setr r15,#%d                 \n',(0+in_mask*2^4)*2^8);

fprintf(fid1,'mov r7, r1 \n');
fprintf(fid1,'cmp r3, #0x100 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'setrl r10, #16\n');
fprintf(fid1,'mov r20, r2 \n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'and r7, #0x7F \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'lsl r7, #9 \n');
fprintf(fid1,'mov r15, r7 \n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');

fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%if(strcmp(cfg_check_type,'vector_sum'))
%    switch(i_precision)
%        case  8
%            fprintf(fid1,'setrl r10, #0x0101     // CONSTANT  \n');
%            fprintf(fid1,'setrh r10, #0x0101     // CONSTANT  \n');
%        case 16
%            fprintf(fid1,'setrl r10, #0x0001     // CONSTANT  \n');
%            fprintf(fid1,'setrh r10, #0x0001     // CONSTANT  \n');
%        case 32
%            fprintf(fid1,'setrl r10, #0x0001     // CONSTANT  \n');
%            fprintf(fid1,'setrh r10, #0x0000     // CONSTANT  \n');
%    end
%        fprintf(fid1,'mov   r11, r10         // CONSTANT  \n');
%end

fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFFFF \n');
fprintf(fid1,'cmp r7, #0x101 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'cmp r7, #0x102 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'cmp r7, #0x103 \n');
fprintf(fid1,'beq #8 \n');
fprintf(fid1,'b #10 \n');
fprintf(fid1,'setrl r10, #0x0101   \n');
fprintf(fid1,'setrh r10, #0x0101   \n');
fprintf(fid1,'b #6 \n');
fprintf(fid1,'setrl r10, #0x0001   \n');
fprintf(fid1,'setrh r10, #0x0001   \n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrl r10, #0x0001   \n');
fprintf(fid1,'setrh r10, #0x0000   \n');
fprintf(fid1,'mov   r11, r10         // CONSTANT  \n');


%fprintf(fid1,'setrl r22, #0x%x       // SIGN_SELC \n',sign_selc);
%fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
%fprintf(fid1,'setrh r23, #0x0%x30    // SHIFT_MODE \n',adder_stage);
%fprintf(fid1,'setrl r23, #0x%x       // SHIFT_VALUE\n',com_shift);
%fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
%fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
%fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
%fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
%fprintf(fid1,'setrl r26, #0x5%x%x%x  // SIGN_DET\n',aux_mode*4,inband_w*4+phase_mode,sign_mode);    
%fprintf(fid1,'setrh r26, #0x0%x%x3              \n',cnt_t,log2(o_precision)-3);
%fprintf(fid1,'setr  r27, #0x%x       // INTEGR LENGTH\n',integr_len);

fprintf(fid1,'setrl r22, #0x0000 \n');
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'cmp r7, #0x01 \n');
fprintf(fid1,'beq #20 \n');
fprintf(fid1,'cmp r7, #0x02 \n');
fprintf(fid1,'beq #35 \n');
fprintf(fid1,'setrh r22, #0x2525 \n');
fprintf(fid1,'setrl r24, #0x557E \n');
fprintf(fid1,'setrh r24, #0x29FF \n');
fprintf(fid1,'setrl r25, #0x557E \n');
fprintf(fid1,'setrh r25, #0x29FF \n');
fprintf(fid1,'cmp r3, #0 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrl r26, #0x5C52 \n');%3*4,1*4+1,2
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrl r26, #0x5012 \n');%0*4,0*4+1,2
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'lsr r7, #12 \n');
fprintf(fid1,'and r7, #0xFF0 \n');
fprintf(fid1,'sub r7, #0x10 \n');
fprintf(fid1,'orr r7, #0x0103 \n');
fprintf(fid1,'movh r26, r7 \n');
fprintf(fid1,'b #34 \n');

fprintf(fid1,'setrh r22, #0x0000 \n');
fprintf(fid1,'setrl r24, #0x000F \n');
fprintf(fid1,'setrh r24, #0x000F \n');
fprintf(fid1,'setrl r25, #0x000F \n');
fprintf(fid1,'setrh r25, #0x000F \n');
fprintf(fid1,'cmp r3, #0 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrl r26, #0x5C40 \n');%3*4,1*4+0,0
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrl r26, #0x5000 \n');%0*4,0*4+0,0
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'lsr r7, #12 \n');
fprintf(fid1,'and r7, #0xFF0 \n');
fprintf(fid1,'sub r7, #0x10 \n');
fprintf(fid1,'orr r7, #0x0003 \n');
fprintf(fid1,'movh r26, r7 \n');
fprintf(fid1,'b #17 \n');

fprintf(fid1,'setrh r22, #0x0404 \n');
fprintf(fid1,'setrl r24, #0x0C5A \n');
fprintf(fid1,'setrh r24, #0x01C3 \n');
fprintf(fid1,'setrl r25, #0x0C5A \n');
fprintf(fid1,'setrh r25, #0x01C3 \n');
fprintf(fid1,'cmp r3, #0 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrl r26, #0x5C51 \n');%3*4,1*4+1,1
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrl r26, #0x5011 \n');%0*4,0*4+1,1
fprintf(fid1,'mov r7, r6 \n');
fprintf(fid1,'lsr r7, #12 \n');
fprintf(fid1,'and r7, #0xFF0 \n');
fprintf(fid1,'sub r7, #0x10 \n');
fprintf(fid1,'orr r7, #0x0103 \n');
fprintf(fid1,'movh r26, r7 \n');

%fprintf(fid1,'setrh r23, #0x0%x30    // SHIFT_MODE \n',adder_stage);
%fprintf(fid1,'setrl r23, #0x%x       // SHIFT_VALUE\n',com_shift);
fprintf(fid1,'mov r7, r1 \n');
fprintf(fid1,'lsr r7, #9 \n');
fprintf(fid1,'cmp r7, #1 \n');
fprintf(fid1,'bge #9 \n');
fprintf(fid1,'mov r7, r1 \n');
fprintf(fid1,'add r7, #31 \n');
fprintf(fid1,'lsr r7, #5 \n');
fprintf(fid1,'sub r7, #1 \n');
fprintf(fid1,'lsl r7, #8 \n');
fprintf(fid1,'orr r7, #0x0030 \n');
fprintf(fid1,'movh r23, r7 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrh r23, #0x0F30 \n');
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'movl r23, r7 \n');
fprintf(fid1,'mov r27, r1 \n');
fprintf(fid1,'add r27, #511 \n');
fprintf(fid1,'lsr r27, #9 \n');
fprintf(fid1,'sub r27, #1 \n');

fprintf(fid1,'dprc  intgnet=2,comshift=2,outlayer=1,intgnet-mode=2,outlayer-mode=0\n');

fprintf(fid1,'//-------------- iowr config -----------------\n');
    fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
    %fprintf(fid1,'setr  r20,#%d   //address   32bit\n',o_addr);
    fprintf(fid1,'mov r20, r4 \n');
    %fprintf(fid1,'setr  r18,#%d   //channel   32bit\n',o_precision/8);
    fprintf(fid1,'mov r18, r6 \n');
    fprintf(fid1,'lsr r18, #16 \n');
    fprintf(fid1,'and r18, #0xFF \n');
    fprintf(fid1,'cmp r18, #0x3 \n');
    fprintf(fid1,'beq #4 \n');
    fprintf(fid1,'cmp r18, #0x4 \n');
    fprintf(fid1,'beq #4 \n');
    fprintf(fid1,'b #4 \n');
    fprintf(fid1,'setrl r18, #4 \n');
    fprintf(fid1,'b #2 \n');
    fprintf(fid1,'setrl r18, #8 \n');


    fprintf(fid1,'setrl r19,#1    //channel number\n');
    fprintf(fid1,'setr  r21,#0    //interval  32bit\n');
    %fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',max(o_precision,32));
    fprintf(fid1,'mov r7, r6 \n');
    fprintf(fid1,'lsl r7, #16 \n');
    fprintf(fid1,'andl r7, #0xFF \n');
    fprintf(fid1,'cmp r7, #5 \n');
    fprintf(fid1,'bgt #3 \n');
    fprintf(fid1,'iowr bw=32bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
    fprintf(fid1,'b #2 \n');
    fprintf(fid1,'iowr bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');

    %fprintf(fid1,'//--------------------------------------------\n');
    fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
    fprintf(fid1,'wait iowr,pe,master0\n');
%fprintf(fid1,'wait interrupt\n');
%fprintf(fid1,'mov r0, #0\n');
%fprintf(fid1,'bl lr\n');

fprintf(fid1,'mov r7,r0\n');
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');

fclose(fid1);
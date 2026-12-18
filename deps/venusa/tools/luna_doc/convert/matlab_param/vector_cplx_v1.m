function vector_cplx_v1(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
i_precision    = 32;%only support 32bit
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
o_precision    = 32;
i_addr_p0      = 1;
i_addr_p1      = 12;
o_addr         = 1024*4;
cfg_shift_type = 0;
cfg_shift      = 32;
cfg_size       = 35;

cfg_check_type = {'cplx_mul','cplx_mul_real','cplx_mul_conj'};
id=1;

%case_name      = strcat('vector_',cfg_check_type{id});

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
in_num = ceil(cfg_size*2*i_precision /128);
switch (cfg_check_type)
    case 'cplx_mul_real'
        ou_num = cfg_size*2 * o_precision/8;
    case 'cplx_mul'
        ou_num = cfg_size*2 * o_precision/8;
    case 'cplx_mul_conj'
        ou_num = cfg_size*2 * o_precision/8;
end

iow_bw=128*o_precision/i_precision;

intval=0;

com_shift = cfg_shift+64*cfg_shift_type;

switch(i_precision)
    case 32
        aux_mode    = 2;
        phase_mode  = 2;
        bs_l        = 1;
        bs_r        = 2;
        if (strcmp(cfg_check_type,'cplx_mul'))
            sign_selc   = hex2dec('3300');
        elseif (strcmp(cfg_check_type,'cplx_mul_conj'))
            sign_selc   = hex2dec('00CC');
        end
        integr_len  = 1;
        if (strcmp(cfg_check_type,'cplx_mul_real'))
            aux_mode    = 0;
            phase_mode  = 1;
            bs_l        = 1;
            bs_r        = 1;
            sign_selc   = hex2dec('0000');
            integr_len  = 0;
        end
        outp_mode   = 6-log2(o_precision);
end

%%%%  recombine cnt0,cnt1,cnt2,cnt3 max value  %%%%
cnt0_value = in_num;
cnt1_value = intval;

%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%%%
%fid1= fopen('../../assembler/test.s','w');
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'rst sel=reset,hub,regtab1,regtab2,regtab3,pecore\n');
% src1/scale_a/src2/scale_b/dst/size/(in_dtype,ou_dtype,shift,api_type)
fprintf(fid1,'ldm  r0, {r0-r6}\n');
fprintf(fid1,'mov r1, r6 \n');
fprintf(fid1,'and r1, #0xFF00 \n');%r1:api_type
fprintf(fid1,'mov r3, r6 \n');
fprintf(fid1,'lsr r3, #16 \n');
fprintf(fid1,'andl r3, #0xFF \n');%r3:out_type

fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0,ch1=m0p1\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=iord1\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');

fprintf(fid1,'//-------------- master config -----------\n');
%fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
%fprintf(fid1,'setrh r8, #%d   //S\n',cnt1_value);
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'andl r7, #0xFF00 \n');
fprintf(fid1,'add r7, #0x100 \n');
fprintf(fid1,'lsr r7, #9 \n');
fprintf(fid1,'movl r8, r7 \n');
fprintf(fid1,'setrh r8, #0 \n');

%if(strcmp(cfg_check_type,'cplx_mul_real'))
%        fprintf(fid1,'setrl r10,#8     //SADDR\n');
%else
%        fprintf(fid1,'setrl r10,#16    //SADDR\n');
%end
fprintf(fid1,'cmp r1, #0x100 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrl r10, #16 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrl r10, #8 \n');

%fprintf(fid1,'setr  r20,#%d   //P0-BASEADDR\n',i_addr_p1);
fprintf(fid1,'mov r20, r2 \n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'setrh r17,#%d                \n',1*2^13);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%if(strcmp(cfg_check_type,'cplx_mul_real'))
%    fprintf(fid1,'setrl r10,#16   //SADDR\n');
%    fprintf(fid1,'setrl r15,#%d                \n',0*16+0*4+3);
%else
%    fprintf(fid1,'setrl r10,#16   //SADDR\n');
%end
fprintf(fid1,'cmp r1, #0x100 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'setrl r10,#16   //SADDR\n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrl r10,#16   //SADDR\n');
fprintf(fid1,'setrl r15,#%d                \n',0*16+0*4+3);


%fprintf(fid1,'setr  r20,#%d   //P0-BASEADDR\n',i_addr_p0);
fprintf(fid1,'mov r20, r0 \n');
fprintf(fid1,'andm r20,#0x7fff\n');
fprintf(fid1,'setrh r17,#%d                \n',1*2^13);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
%if(strcmp(cfg_check_type,'cplx_mul_real'))
%        fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4,dcl4\n');
%else
%        fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
%end
fprintf(fid1,'cmp r1, #0x100 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4,dcl4\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1\n');

fprintf(fid1,'//-------------- pe config ---------------\n');

%fprintf(fid1,'setrl r22, #0x%x       // SIGN_SELC \n',sign_selc);
fprintf(fid1,'cmp r1, #0x000 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'cmp r1, #0x200 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'b #4 \n');
fprintf(fid1,'setrl r22, #0x3300 \n');
fprintf(fid1,'b #2 \n');
fprintf(fid1,'setrl r22, #0x00cc \n');

fprintf(fid1,'setrh r22, #0x2525     // SWICH_MUX \n');
fprintf(fid1,'setrh r23, #0x0020     // SHIFT_MODE \n');
%fprintf(fid1,'setrl r23, #0x%x       // SHIFT_VALUE\n',com_shift);
fprintf(fid1,'mov r7, r5 \n');
fprintf(fid1,'and r7, #0xFF \n');
fprintf(fid1,'movl r23, r7 \n');

fprintf(fid1,'setr  r24, #0x29FF557E // MMAC01\n');
fprintf(fid1,'setr  r25, #0x29FF557E // MMAC23\n');
%fprintf(fid1,'setrl r26, #0x%x%x%x2  // SIGN_DET\n',bs_r*4+bs_l,aux_mode*4,phase_mode);   
%fprintf(fid1,'setrh r26, #0x01%x3               \n',log2(o_precision)-3);
%fprintf(fid1,'setr  r27, #0x%x       // INTEGR LENGTH\n',integr_len);
%fprintf(fid1,'dprc  intgnet=0,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=%d\n',outp_mode);
fprintf(fid1,'cmp r1, #0x100 \n');
fprintf(fid1,'beq #5 \n');
fprintf(fid1,'setrl r26, #0x9822 \n');
fprintf(fid1,'setr r27, #1 \n');
fprintf(fid1,'b #4 \n');
fprintf(fid1,'setrl r26, #0x5012 \n');
fprintf(fid1,'setr r27, #0 \n');
fprintf(fid1,'cmp r3, #1 \n');
fprintf(fid1,'beq #6 \n');
fprintf(fid1,'cmp r3, #2 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'setrh r26, #0x0123 \n');
fprintf(fid1,'dprc  intgnet=0,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=1\n');
fprintf(fid1,'b #6 \n');
fprintf(fid1,'setrh r26, #0x0103 \n');
fprintf(fid1,'dprc  intgnet=0,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=3\n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'setrh r26, #0x0113 \n');
fprintf(fid1,'dprc  intgnet=0,comshift=0,outlayer=1,intgnet-mode=2,outlayer-mode=2\n');

fprintf(fid1,'//-------------- iowr config -----------------\n');
    %fprintf(fid1,'setr  r20,#%d   //address       \n',o_addr);
    fprintf(fid1,'mov r20, r4 \n');
    %fprintf(fid1,'setr  r18,#%d   //channel length\n',ou_num);
    %fprintf(fid1,'setrl r19,#1    //channel number\n');
    %fprintf(fid1,'setr  r21,#0    //interval      \n');
    %fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);

    fprintf(fid1,'mov r18, r5 \n');
    fprintf(fid1,'lsr r18, #8 \n');
    fprintf(fid1,'cmp r3, #1 \n');
    fprintf(fid1,'beq #9 \n');
    fprintf(fid1,'cmp r3, #2 \n');
    fprintf(fid1,'beq #13 \n');
    fprintf(fid1,'lsl r18, #3 \n');
    fprintf(fid1,'setrl r19,#1    //channel number\n');
    fprintf(fid1,'setr  r21,#0    //interval      \n');
    fprintf(fid1,'iowr bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
    fprintf(fid1,'b #12 \n');
    fprintf(fid1,'lsl r18, #1 \n');
    fprintf(fid1,'setrl r19,#1    //channel number\n');
    fprintf(fid1,'setr  r21,#0    //interval      \n');
    fprintf(fid1,'iowr bw=32bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
    fprintf(fid1,'b #6 \n');
    fprintf(fid1,'lsl r18, #2 \n');
    fprintf(fid1,'setrl r19,#1    //channel number\n');
    fprintf(fid1,'setr  r21,#0    //interval      \n');
    fprintf(fid1,'iowr bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');

    %fprintf(fid1,'//--------------------------------------------\n');
    fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
    fprintf(fid1,'wait master0,pe,iowr\n');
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

end
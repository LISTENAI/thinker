%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
function activate_v4(filename, funcname)
fid1= fopen(filename,'w');
i_addr     = 0  ;
length      = 24333 ;

o_addr     = 196608;

%act_type   = {'relu','prelu','relux'};
id         = 1  ;
act_type = 'relu';

i_precision=  8 ;
o_precision= 32 ;%if relux, 8bit only

relu_shift =  0  ;
prelu_para=  6  ;

relu_x     =  18  ;


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
if(strcmp(act_type,'relu') || strcmp(act_type,'relux'))
    cnn_shift_total = (relu_shift)+(63)*2^8+1*2^15;
elseif(strcmp(act_type,'prelu'))
    cnn_shift_total = (relu_shift)+(relu_shift+prelu_para)*2^8+1*2^15;
else
    cnn_shift_total = 0;
end

if(strcmp(act_type,'relux'))
    relux_en = 1;
else
    relux_en = 0;
end

io_rate = floor(o_precision/i_precision);
switch(io_rate)
    case 4  
        inband   = 256/4;
        inband_w = 0;
    case 2  
        inband   = 256/2;
        inband_w = 0;
    otherwise 
        inband   = 256;
        inband_w = 1;
end
in_num  =  ceil(length*i_precision/inband);    %modify 64 bandwidth to 256
ou_num  =  length*o_precision/8;
iow_bw  =  inband*o_precision/i_precision;

switch(i_precision)
    case  8
        if(o_precision==32)
            sign_mode   = 1;
            phase_mode  = 1;
            mlpx_selc   = hex2dec('2424');
            mmac0       = hex2dec('5542');
            mmac1       = hex2dec('29C3');
            mmac2       = hex2dec('5542');
            mmac3       = hex2dec('29C3');
            intg_mode   = 3;
            cnt_t       = 1; 
            rshift_mode = 1;
            in_dtype    = 2;
            outp_mode   = 0;
        else
            sign_mode   = 0;
            phase_mode  = 0;
            mlpx_selc   = hex2dec('4444');
            mmac0       = hex2dec('5442');
            mmac1       = hex2dec('5442');
            mmac2       = hex2dec('5442');
            mmac3       = hex2dec('5442');
            intg_mode   = 4;
            cnt_t       = 0; 
            rshift_mode = 0;
            in_dtype    = 1;
            outp_mode   = 4-log2(o_precision);
        end
    case 16
        sign_mode   = 1;
        phase_mode  = 1;
        mlpx_selc   = hex2dec('2424');
        mmac0       = hex2dec('5542');
        mmac1       = hex2dec('29C3');
        mmac2       = hex2dec('5542');
        mmac3       = hex2dec('29C3');
        intg_mode   = 3;
        cnt_t       = 1; 
        rshift_mode = 1;
        in_dtype    = 2;
        outp_mode   = 5-log2(o_precision);
    case 32
        sign_mode   = 2;
        phase_mode  = 1;
        mlpx_selc   = hex2dec('2525');
        mmac0       = hex2dec('557E');
        mmac1       = hex2dec('29FF');
        mmac2       = hex2dec('557E');
        mmac3       = hex2dec('29FF');
        intg_mode   = 2;
        cnt_t       = 1; 
        rshift_mode = 2;
        in_dtype    = 3;
        outp_mode   = 6-log2(o_precision);
end

%%%%  recombine cnt0,cnt1,cnt2,cnt3 max value  %%%%
%r8_value_low  = mod(in_num,256)+mod(intval,256)*2^8;
%r9_value_low  = floor(in_num/256)+floor(intval/256)*2^8;
intval = 0;
cnt0_value = in_num;
cnt1_value = intval;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'rst sel=reset,hub,regtab1,regtab2,regtab3,master1,pecore\n');
if(io_rate==4)
    fprintf(fid1,'mnts sel=iord,ch0=m1\n');
    fprintf(fid1,'mnts sel=mas1,p0=iord0\n');
    fprintf(fid1,'mnts sel=pe,row=7\n');
else
    fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
    fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
    fprintf(fid1,'mnts sel=pe,row=m0l\n');
end
fprintf(fid1,'mnts sel=iowr,din=pe\n');

fprintf(fid1,'//-------------- master config -----------\n');
if(io_rate==4)
    fprintf(fid1,'setr  r8,  #%d\n',i_addr);
    fprintf(fid1,'setrl r12, #%d\n',cnt0_value);
    fprintf(fid1,'setrl r13, #1 \n');
    fprintf(fid1,'setrh r13, #1 \n');
    fprintf(fid1,'setrl r14, #1 \n');
    fprintf(fid1,'ares mode=master1,io=0,idle=0,extend=4,step=8\n');
else
    fprintf(fid1,'setrl r8, #%d   //S\n',cnt0_value);
    switch(io_rate)
        %case 4
        %    fprintf(fid1,'setrl r10,#8   //SADDR\n');
        case 2 
            fprintf(fid1,'setrl r10,#16   //SADDR\n');
        otherwise
            fprintf(fid1,'setrl r10,#32  //SADDR\n');
    end
    fprintf(fid1,'setr r20,#%d   //P0-BASEADDR\n',i_addr);
    fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
    fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
    fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
    fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
end

fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
switch(i_precision)
    case  8
        if(o_precision==32)
            fprintf(fid1,'setrl r10, #0x0001     // CONSTANT  \n');
            fprintf(fid1,'setrh r10, #0x0001     // CONSTANT  \n');
        else
            fprintf(fid1,'setrl r10, #0x0101     // CONSTANT  \n');
            fprintf(fid1,'setrh r10, #0x0101     // CONSTANT  \n');
        end
    case 16
        fprintf(fid1,'setrl r10, #0x0001     // CONSTANT  \n');
        fprintf(fid1,'setrh r10, #0x0001     // CONSTANT  \n');
    case 32
        fprintf(fid1,'setrl r10, #0x0001     // CONSTANT  \n');
        fprintf(fid1,'setrh r10, #0x0000     // CONSTANT  \n');
end

if(strcmp(act_type,'relux'))
    fprintf(fid1,'setrl r8, #0x%x    // CONSTANT  \n',relu_x);
end
fprintf(fid1,'mov   r11, r10         // CONSTANT  \n');
fprintf(fid1,'setrl r22, #0x0000     // SIGN_SELC \n');
fprintf(fid1,'setrh r22, #0x%x       // SWICH_MUX \n',mlpx_selc);
fprintf(fid1,'setrh r23, #0x00%x0    // SHIFT_MODE\n',rshift_mode);
fprintf(fid1,'setrl r23, #0x%x       // SHIFT_VALUE\n',cnn_shift_total);
fprintf(fid1,'setrl r24, #0x%x       // MMAC0\n',mmac0);
fprintf(fid1,'setrh r24, #0x%x       // MMAC1\n',mmac1);
fprintf(fid1,'setrl r25, #0x%x       // MMAC2\n',mmac2);
fprintf(fid1,'setrh r25, #0x%x       // MMAC3\n',mmac3);
fprintf(fid1,'setrl r26, #0x5%x%x%x  // SIGN_DET\n',relux_en+12,inband_w*4+phase_mode,sign_mode);    
fprintf(fid1,'setrh r26, #0x0%x%x%x             \n',cnt_t,log2(o_precision)-3,in_dtype);
fprintf(fid1,'setr  r27, #0x0000     // INTEGR LENGTH\n');
fprintf(fid1,'dprc  intgnet=0,comshift=0,outlayer=0,intgnet-mode=%d,outlayer-mode=%d\n',intg_mode,outp_mode);

fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setr  r20,#%d   //address        \n',o_addr);
fprintf(fid1,'setr  r18,#%d   //channel length \n',ou_num);
fprintf(fid1,'setrl r19,#1    //channel number \n');
fprintf(fid1,'setr  r21,#0    //interval       \n');
fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',iow_bw);
if(io_rate==4)
    fprintf(fid1,'init start-master1,start-pe,start-iowr\n');
    fprintf(fid1,'wait iowr,pe,master1\n');
else
    fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
    fprintf(fid1,'wait iowr,pe,master0\n');
end
fprintf(fid1,'wait interrupt\n');

fclose(fid1);
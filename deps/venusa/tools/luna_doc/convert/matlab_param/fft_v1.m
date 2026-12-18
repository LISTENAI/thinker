%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
function fft_v1(filename, funcname)
fid1= fopen(filename,'w');
loop   =0;
sim_cnt=0;

fft_length = 64;
i_addr=0;
o_addr=8192;

i_addr_image = i_addr + fft_length*4;
o_addr_image = o_addr + fft_length*4;

complx=1;

% FFT
% IFFT
% CR256-FFT 
% CR256-IFFT
% CR257-FFT
% CR257-IFFT
mode0_s  = {'FFT','IFFT','CR256-FFT','CR256-IFFT','CR257-FFT','CR257-IFFT'};
mode0_id = 1;
mode0 = 'FFT';

% NORMAL 
% SHORTEN 
mode1_s  = {'NORMAL','SHORTEN','REALONLY'};
mode1_id = 3;
mode1 = 'NORMAL';

% 0:RIRIRIRI 1:RRRRIIII
i_format = 0;

% 0:RIRIRIRI 1:RRRRIIII
o_format = 0;



%%%%%%%%%%   generate  macro instruction
%%%%%%%%%%   generate  macro instruction
fprintf(fid1,'//===============\n');
fprintf(fid1,'//load input data\n');
fprintf(fid1,'//===============\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3,iord,hub,pecore\n');

if(complx==1)
    fprintf(fid1,'//-------------- connect -----------------\n');
    fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
    fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
    fprintf(fid1,'mnts sel=slv,din=m0l\n');
    fprintf(fid1,'mnts sel=mem,wr=on\n');
    fprintf(fid1, 'mov  r1, #0\n');
    fprintf(fid1,'//-------------- master config ---------------\n');
    switch mode0
        case {'FFT','IFFT'}
            fprintf(fid1,'setrl r8, #%d   //S\n',fft_length/4);
            fprintf(fid1,'setrl r10,#%d    //SADDR\n',32);
            fprintf(fid1,'setrl r20,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
            fprintf(fid1,'setrh r20,#%d                \n',floor(i_addr/2^16));
            fprintf(fid1,'setrl r15,#%d                \n',(strcmp(mode0,'IFFT')+strcmp(mode0,'CR256-IFFT')+strcmp(mode1,'CR257-IFFT'))*2^6); %conj%
            fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
            fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
            fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
            fprintf(fid1,'ares mode=master0,sel=select3,sel_dp0,sel_data_sour3\n');
            fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1,sel_data_sour3\n');
            fprintf(fid1,'//--------------slave config ----------------\n');
            fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
            fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',fft_length*2/2);
            fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
            fprintf(fid1,'setrl r19,#2      //C[15: 0]\n');
            fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
            fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
            fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');
            fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2\n');
            fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');
            fprintf(fid1,'//--------------------------------------------\n');
            fprintf(fid1,'init start-master0,start-slave0,start-iord\n');
            fprintf(fid1,'wait master0,slave0\n');
            fprintf(fid1,'movl r23,r38\n');
            fprintf(fid1,'add r1, r23\n');
        case {'CR256-FFT','CR257-FFT','CR256-IFFT','CR257-IFFT'}
            fprintf(fid1,'seti mnt_mode,clr=0\n');
            fprintf(fid1,'setrl r8, #%d   //S\n',fft_length/8);
            fprintf(fid1,'setrl r10,#32    //SADDR\n');
            fprintf(fid1,'setrl r20,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
            fprintf(fid1,'setrh r20,#%d                \n',floor(i_addr/2^16));
            fprintf(fid1,'setrl r15,#%d                \n',(strcmp(mode0,'IFFT')+strcmp(mode0,'CR256-IFFT')+strcmp(mode1,'CR257-IFFT'))*2^6); %conj%
            fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
            fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
            fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
            fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour3\n');
            fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1,sel_data_sour3\n');
            fprintf(fid1,'//--------------slave config ----------------\n');
            fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',fft_length*2/2);
            fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
            fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
            fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
            fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');
            fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');
            fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2\n');
            fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');
            fprintf(fid1,'//--------------------------------------------\n');
            fprintf(fid1,'init start-master0,start-slave0,start-iord\n');
            fprintf(fid1,'wait master0,slave0\n'); %% read original data 0~N/2-1
            fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
            fprintf(fid1,'setrl r8, #%d   //S\n',fft_length/8);
            fprintf(fid1,'setrl r10,#32    //SADDR\n');
            fprintf(fid1,'setrl r20,#%d   //P0-BASEADDR\n',mod((i_addr+8),2^16));
            fprintf(fid1,'setrh r20,#%d                \n',floor((i_addr+8)/2^16));
            fprintf(fid1,'setrl r15,#%d                \n',2*16+3*4+(strcmp(mode0,'FFT')+strcmp(mode0,'CR256-FFT')+strcmp(mode1,'CR257-FFT'))*2^6+8*2^12);
            fprintf(fid1, 'ares mode=master0,sel=select3,sel_dp1,sel_data_sour3\n');
            fprintf(fid1, 'setrh r15, #%d\n', 1*2^0);
            fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
            fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
            fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
            fprintf(fid1,'ares mode=master0,sel=select3,sel_dp0,sel_data_sour3\n');
            fprintf(fid1,'//--------------slave config ----------------\n');
            fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',fft_length*2/2);
            fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
            fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
            fprintf(fid1,'setrh r19,#%d     //lm_base_addr\n',fft_length/4-1);
            fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');%
            fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');%
            fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2,reverse_wr=1\n');
            fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit,fftkeep=1\n');
            fprintf(fid1,'seti mnt_mode,clr=1\n');
            fprintf(fid1,'init start-master0,start-slave0,start-iord\n');
            fprintf(fid1,'wait master0,slave0\n'); %% read conj recover data from 1~N/2
            fprintf(fid1,'movl r23,r38\n');
            fprintf(fid1,'add r1, r23\n');
            if(strcmp(mode0,'CR257-FFT'))
                %             fprintf(fid1,'setr r18,#%d \n',i_addr+fft_length*8/2);
                %             fprintf(fid1,'ldm r18,{r8,r9} \n');
                fprintf(fid1,'setr r8, #%d   //S\n',real(x0(fft_length/2+1)));
                fprintf(fid1,'setr r9, #%d   //S\n',imag(x0(fft_length/2+1)));
            else
                fprintf(fid1,'setr r18,#%d \n',i_addr+4+537001984);
                fprintf(fid1,'ldm r18,{r8,r9} \n');
                fprintf(fid1,'setr r9, #0   //S\n');
                fprintf(fid1, 'seti mem_mode,we=2,addr=0\n')
            end
            fprintf(fid1,'seti mem_mode,we=3,addr=1024\n');
            
    end
else%% complx==0
        fprintf(fid1,'//-------------- connect -----------------\n');
        fprintf(fid1,'mnts sel=mas0,p0=iord0,p1=iord1\n');
        fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
        fprintf(fid1,'mnts sel=slv,din=m0l\n');
        fprintf(fid1,'mnts sel=mem,wr=on\n');
        fprintf(fid1, 'mov  r1, #0\n');
        fprintf(fid1,'//-------------- master config ---------------\n');
        switch mode0
            case {'FFT','IFFT'}
                fprintf(fid1,'setrl r8, #%d   //S\n',fft_length/4);
                fprintf(fid1,'setrl r10,#%d    //SADDR\n',16);
                fprintf(fid1,'setrl r20,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
                fprintf(fid1,'setrh r20,#%d                \n',floor(i_addr/2^16));
                fprintf(fid1,'setrl r15,#%d                \n',0*2^4+0*2^2+3*2^0);
                fprintf(fid1,'setrh r17,#%d                \n',1*2^13);
                fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
                fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000000]\n');
                fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
                fprintf(fid1,'ares mode=master0,sel=select3,dcl5,sel_data_sour3\n');
                fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1,sel_data_sour3\n')
                fprintf(fid1,'//--------------slave config ----------------\n');
                fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
                fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',fft_length*2/2);
                fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
                fprintf(fid1,'setrl r19,#2      //C[15: 0]\n');
                fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
                fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');%
                fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');%
                fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2\n');
                fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');
                fprintf(fid1,'//--------------------------------------------\n');
                fprintf(fid1,'init start-master0,start-slave0,start-iord\n');
                fprintf(fid1,'wait master0,slave0\n');
                fprintf(fid1,'movl r23,r38\n');
                fprintf(fid1,'add r1, r23\n');
        end

end






fprintf(fid1,'//===============\n');
fprintf(fid1,'//pe && slave    \n');
fprintf(fid1,'//===============\n');


fprintf(fid1,'setr  r22, #0x252599AA // SIGN_SELC  \n');
fprintf(fid1,'setrh r23, #0xA020     // SHIFT_MODE \n');
fprintf(fid1,'setr  r24, #0x29FF557E // MMAC0\n'      );
fprintf(fid1,'setr  r25, #0x29FF557E // MMAC2\n'      );
fprintf(fid1,'setrl r26, #0x9A22     // SIGN_DET\n'   );   
fprintf(fid1,'setrh r26, #0x0123            \n'       );
fprintf(fid1,'setr  r27, #0x1       // INTEGR LENGTH\n' );
fprintf(fid1,'add r23, #0x1E       // SHIFT_VALUE\n');
fprintf(fid1,'dprc  intgnet=2,comshift=1,outlayer=0,intgnet-mode=2,outlayer-mode=1\n');

fprintf(fid1,'//--------------slave config ----------------\n');
fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',fft_length*2/2);
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
fprintf(fid1,'setrl r19,#2      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');%
fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');%
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');


fprintf(fid1,'mnts sel=mas0,p0=mem,p1=cos\n');
fprintf(fid1,'mnts sel=mem,rd0=on,wr=on\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n'); %row = p0[128:255]; col = p1[255:0]; bias = p0[127:0]
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=cos,rd=on\n');
fprintf(fid1,'seti mnt_mode,clr=0\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3,master0\n');
%master common configuration%%%%%%%%%%%%
fprintf(fid1,'setrl r19,#2   //P1-DATLENGTH\n');      %256bit
fprintf(fid1,'setrl r10,#8    //SADDR+TADDR\n'  );
fprintf(fid1,'setrl r11,#0     //SADDR+TADDR\n' );
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over1,eac[0000],cas[00000101]\n');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%slave common configuration%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

for ii=1:1:log2(fft_length)-1 %log2(fft_length) be changed to log4(fft_length)  
        fprintf(fid1,'//------------------- master0 config -------------------\n');
        bl=min(fft_length/4,2^(ii-1));bh=fft_length/4/bl;
        fprintf(fid1,'setrl r8, #%d   //S+T\n',bl);
        fprintf(fid1,'setrh r8, #%d   //R+W\n',0);
        fprintf(fid1,'setrl r9, #%d   //S+T\n',bh);
        fprintf(fid1,'setrh r9, #%d   //R+W\n',0);
        fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');       
        fprintf(fid1,'setrl r10,#1    //SADDR+TADDR\n' );
        fprintf(fid1,'setrl r11,#%d   //SADDR+TADDR\n',bl);
        if(mod(ii,2)==1)
                fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',1024);       
                fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',0); 
        else
                fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',1536);       
                fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',512); 
        end
        fprintf(fid1,'setrh r17,#%d    //rdlm_en\n',6+1*2^10);
        fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
            
        if ii==1 
                fprintf(fid1,'setrl r16,#0x0300           \n');% S rshift 32bit
        else
                fprintf(fid1,'setrl r16,#0x0003           \n');% S rshift 32bit
        end
        
        fprintf(fid1,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0\n');
        fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1\n');
        
        if(mod(ii,2)==1)
            fprintf(fid1,'seti reg_mode,cfg=1,idx=14,val=512      //grp_oft_addr1[15: 0]\n');
            fprintf(fid1,'seti reg_mode,cfg=1,idx=15,val=1536     //grp_oft_addr1[15: 0]\n');
        else
            fprintf(fid1,'seti reg_mode,cfg=1,idx=14,val=0      //grp_oft_addr1[15: 0]\n');
            fprintf(fid1,'seti reg_mode,cfg=1,idx=15,val=1024   //grp_oft_addr1[15: 0]\n');
        end    
        fprintf(fid1,'//--------------------------------------------\n');
        fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
        fprintf(fid1,'wait master0,slave0,pe\n');
        fprintf(fid1,'movl r23,r38\n');
        fprintf(fid1,'add r1, r23\n');
        fprintf(fid1,'add  r23,#0x1E\n');
        fprintf(fid1,'seti reg_mode,cfg=0,idx=0\n');
end


%%%%%%%%%%%%%%%      last stage process  %%%%%%%%%%%%%%%%%%%
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=cos\n');
fprintf(fid1,'mnts sel=mem,rd0=on,wr=on\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n'); %row = p0[128:255]; col = p1[255:0]; bias = p0[127:0]
fprintf(fid1,'mnts sel=slv,din=pe\n');
fprintf(fid1,'mnts sel=cos,rd=on\n');
fprintf(fid1,'//------------------- pe shift -------------------\n');

if strcmp(mode0, 'IFFT') || strcmp(mode0, 'CR256-IFFT')
    fprintf(fid1, 'setrl r23,#0x1E\n');
    fprintf(fid1, 'mov r2, #%d\n', log2(fft_length));
    fprintf(fid1, 'ldro  r7,r0,#16\n');
    fprintf(fid1, 'ldro r6, r7, #0\n');
    fprintf(fid1, 'sub r2, r6\n');
    fprintf(fid1, 'sub r2, r1\n');
    fprintf(fid1, 'add r23, r2\n');
    fprintf(fid1, 'seti reg_mode,cfg=0,idx=0\n');
end

fprintf(fid1,'//------------------- master0 config -------------------\n');

bl=fft_length/4;bh=fft_length/4/bl;
fprintf(fid1,'setrl r8, #%d   //S+T\n',bl);
fprintf(fid1,'setrh r8, #%d   //R+W\n',0);
fprintf(fid1,'setrl r9, #%d   //S+T\n',bh);
fprintf(fid1,'setrh r9, #%d   //R+W\n',0);
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'setrl r10,#1    //SADDR+TADDR\n' );
fprintf(fid1,'setrl r11,#%d   //SADDR+TADDR\n',bl);
fprintf(fid1,'setrl r19,#%d   //P1-DATLENGTH\n',2);      %256bit
fprintf(fid1,'setrh r17,#%d    //rdlm_en\n',6+1*2^10);
if(mod(log2(fft_length),2)==1)
    fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',1024);
    fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',0);
else
    fprintf(fid1,'setrl r20,#%d   //P10-BASEADDR\n',1536);
    fprintf(fid1,'setrh r20,#%d   //P11-BASEADDR\n',512);
end
 fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
 fprintf(fid1,'setrl r10,#8    //SADDR+TADDR\n' );
 fprintf(fid1,'setrl r11,#0     //SADDR+TADDR\n' );

 fprintf(fid1,'setrh r20,#%d   //P10-BASEADDR\n',1024/fft_length);
 fprintf(fid1,'setrl r20,#0   //P10-BASEADDR\n');
 fprintf(fid1,'setrl r15,#%d                \n',0*16+3*4+0);
 fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1\n');
     
 fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over1,eac[0000],cas[00000101]\n');
 fprintf(fid1,'setrl r16,#0x0003           \n');% S rshift 32bit
 fprintf(fid1,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_data_sour4,sel_dp0\n');
 
 
fprintf(fid1,'//--------------slave config ----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',fft_length*2/2);
fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');
fprintf(fid1,'setrl r19,#2      //C[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
if(mod(log2(fft_length),2)==1)
    fprintf(fid1,'setrl r20,#512    //grp_oft_addr0[15: 0]\n');%
    fprintf(fid1,'setrh r20,#1536   //grp_oft_addr1[15: 0]\n');%
else
    fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');%
    fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');%
end
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=1,format=1,precision=2\n');
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=256bit\n');
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0,start-pe,start-slave0\n');
fprintf(fid1,'wait master0,slave0,pe\n');


       
%fprintf(fid1,'//================output ====================\n');
%%%%% output mode %%%%%%
outband_fix = 1;
switch mode1
    case 'NORMAL'
        outlen_fix = 1;
        outband_fix = 1;
    case 'SHORTEN'
        outlen_fix = 2;
        outband_fix = 1;
    case 'REALONLY'
        outlen_fix = 1;
        outband_fix = 2;
end


fprintf(fid1,'mnts sel=mas0,p0=mem\n');
fprintf(fid1,'mnts sel=mem,rd0=on\n');
fprintf(fid1,'mnts sel=iowr,din=m0l\n');
fprintf(fid1,'setrl r8, #%d   //S+T\n',fft_length/8);
fprintf(fid1,'setrh r8, #%d   //R+W\n',0);
fprintf(fid1,'setrl r9, #%d   //S+T\n',2/outlen_fix);
fprintf(fid1,'setrh r9, #%d   //R+W\n',0);

fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000000],ces[00]\n');
fprintf(fid1,'setrh r17,#0x2    //rdlm_en\n');

fprintf(fid1,'setrl r10,#%d    //SADDR+TADDR\n',2^14/fft_length);
fprintf(fid1,'setrl r11,#%d    //SADDR+TADDR\n',2^11);
if(mod(log2(fft_length),2)==1)
        fprintf(fid1,'setrl r20,#512    //grp_oft_addr0[15: 0]\n');%
        fprintf(fid1,'setrh r20,#1536   //grp_oft_addr1[15: 0]\n');%
else
        fprintf(fid1,'setrl r20,#0      //grp_oft_addr0[15: 0]\n');%
        fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');%
end
fprintf(fid1,'setrl r16,#0x0300           \n');% S rshift 32bit
if(strcmp(mode1,'REALONLY'))
    fprintf(fid1,'setrl r15,#%d                \n',(strcmp(mode0,'IFFT')+strcmp(mode0,'CR256-IFFT')+strcmp(mode1,'CR257-IFFT'))*2^6+0*2^4+1*2^2+3*2^0); %conj%
else
    fprintf(fid1,'setrl r15,#%d                \n',(strcmp(mode0,'IFFT')+strcmp(mode0,'CR256-IFFT')+strcmp(mode1,'CR257-IFFT'))*2^6); %conj%
end
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0000],cas[00000101]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over2\n');
fprintf(fid1,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line0,sel_dp0,sel_data_sour4\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_dp1,sel_data_sour4\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
    fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
    fprintf(fid1,'setrl r20,#%d   //address low  16bit\n',mod(o_addr,2^16));
    fprintf(fid1,'setrh r20,#%d   //address high 16bit\n',floor(o_addr/2^16));
    fprintf(fid1,'setrl r18,#%d   //channel length low  16bit\n',8*fft_length/outlen_fix/outband_fix);
    fprintf(fid1,'setrh r18,#%d   //channel length high 16bit\n',0);
    fprintf(fid1,'setrl r19,#1    //channel number\n');
    fprintf(fid1,'setrl r21,#0    //interval low  16bit\n');
    fprintf(fid1,'setrh r21,#0    //interval high 16bit\n');
    fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',256/outband_fix);

fprintf(fid1,'seti mnt_mode,clr=0\n');
fprintf(fid1,'init start-master0,start-iowr\n');
fprintf(fid1,'wait master0,iowr\n');
fprintf(fid1, 'ldro  r7,r0,#16\n');
fprintf(fid1, 'str   r1, [r7]\n');

if(mod(log2(fft_length), 2) == 0)
    fprintf(fid1,'seti mem_mode,we=0,addr=1025\n');
else
    fprintf(fid1,'seti mem_mode,we=0,addr=1537\n');
end

if(complx==0)
    fprintf(fid1, 'setr r7, #%d\n', o_addr+4+537001984);
    fprintf(fid1, 'str r8, [r7]\n');
end

fprintf(fid1,'mov r0, #0\n');
fprintf(fid1,'bl     lr\n');
fclose(fid1);

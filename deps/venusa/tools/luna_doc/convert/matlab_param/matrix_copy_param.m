function matrix_copy_param(filename, funcname)

%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%

i_addr    =  0x0000;
o_addr    =  0xc000;

precision = 32;%8/32


h         = 34;
w         = 76;
c         = 7;


loop_num      = c; 
i_inv     = w*precision/8; 
o_inv     = w*c*precision/8; 
i_addr_inc = w*h*precision/8;  
o_addr_inc = w*precision/8; 


offset = 0;
i_addr_offset    =  offset; offset += 4;
o_addr_offset    =  offset; offset += 4;

precision_offset = offset; offset += 4;

h_offset         = offset; offset += 4;
w_offset         = offset; offset += 4;
c_offset         = offset; offset += 4;

loop_num_offset      = offset; offset += 4;
i_inv_offset     = offset; offset += 4;
o_inv_offset     = offset; offset += 4;
i_addr_inc_offset = offset; offset += 4;
o_addr_inc_offset = offset; offset += 4;


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%% calculate NPU parameter %%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%fid1= fopen('test.s','w');

fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);

%-------------------loop_control----------------------
%fprintf(fid1,'movl r1,#%d\n',mod(i_addr,2^16));
%fprintf(fid1,'movh r1,#%d\n',floor(i_addr/2^16));
fprintf(fid1,'ldro r1,r0,#%d\n',i_addr_offset);
fprintf(fid1,'andm r1,#0x7fff\n');

%fprintf(fid1,'movl r2,#%d\n',mod(i_addr_inc,2^16));
%fprintf(fid1,'movh r2,#%d\n',floor(i_addr_inc/2^16));
fprintf(fid1,'ldro r2,r0,#%d\n',i_addr_inc_offset);

%fprintf(fid1,'movl r3,#%d\n',mod(o_addr,2^16));
%fprintf(fid1,'movh r3,#%d\n',floor(o_addr/2^16));
fprintf(fid1,'ldro r3,r0,#%d\n',o_addr_offset);

%fprintf(fid1,'movl r4,#%d\n',mod(o_addr_inc,2^16));
%fprintf(fid1,'movh r4,#%d\n',floor(o_addr_inc/2^16));
fprintf(fid1,'ldro r4,r0,#%d\n',o_addr_inc_offset);

%fprintf(fid1,'mov r5,#%d\n',loop_num                );
fprintf(fid1,'ldro r5,r0,#%d\n',loop_num_offset         );

fprintf(fid1,'__loop_start:\n'                        );
%-----------------------------------------------------

%%%%%%%%%%%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%%

fprintf(fid1,'rst sel=reset,hub,pecore,regtab1,regtab2,regtab3\n');
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
fprintf(fid1,'mnts sel=iowr,din=m0l\n');
fprintf(fid1,'//-------------- master config ---------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setrl r8, #%d   //S+T\n',ceil(w*precision/256));  %cnt-0 
fprintf(fid1,'ldro r7,r0,#%d\n',w_offset);
fprintf(fid1,'ldro r6,r0,#%d\n',precision_offset);
fprintf(fid1,'mul r7,r6\n');
fprintf(fid1,'add r7,#255\n');
fprintf(fid1,'lsr r7,#8\n');
fprintf(fid1,'movl r8,r7\n');

fprintf(fid1,'setrh r8, #%d   //S+T\n',1);  %cnt-1 
%fprintf(fid1,'setrl r9, #%d   //S+T\n',h);  %cnt-2
fprintf(fid1,'ldro r7,r0,#%d\n',h_offset);
fprintf(fid1,'movl r9,r7\n');

%fprintf(fid1,'setrh r9, #%d   //R+W\n',0);     %cnt-3
fprintf(fid1,'ares mode=master0,sel=select0,chs[0000],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
%fprintf(fid1,'setr r20,#%d   //P00-BASEADDR\n',i_addr);
fprintf(fid1,'mov r20, r1\n');
fprintf(fid1,'setrl r10,#32    //SADDR+TADDR\n');    %cnt0 addr interval    
%fprintf(fid1,'setr r11,#%d   //HADDR+CADDR\n',i_inv);  %cnt2 addr interval 
fprintf(fid1,'ldro r11,r0,#%d\n',i_inv_offset);
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over2,eac[0010],cas[00000101]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
%fprintf(fid1,'setr r20, #%d\n',o_addr);
fprintf(fid1,'mov r20, r3\n');
%fprintf(fid1,'setr r18,#%d     //channel length low  16bit\n',w*precision/8 );

fprintf(fid1,'ldro r7,r0,#%d\n',w_offset);
fprintf(fid1,'ldro r6,r0,#%d\n',precision_offset);
fprintf(fid1,'mul r7,r6\n');
fprintf(fid1,'lsr r7,#3\n');
fprintf(fid1,'mov r18,r7\n');

%fprintf(fid1,'setrl r19,#%d     //channel number\n',h );
fprintf(fid1,'ldro r19,r0,#%d\n',h_offset);

%fprintf(fid1,'setr  r21,#%d     //interval      \n',o_inv);
fprintf(fid1,'ldro r21,r0,#%d\n',o_inv_offset);

fprintf(fid1,'iowr bw=%dbit,ch3=0,ch2=0,ch1=0,ch0=1\n',256);
fprintf(fid1,'//--------------------------------------------\n');
fprintf(fid1,'init start-master0,start-iowr\n');
fprintf(fid1,'wait master0,iowr\n');

%-----------------------------loop_control-----------------------------------
fprintf(fid1,'cmp r5,#1\n');
fprintf(fid1,'beq __loop_end\n');
fprintf(fid1,'add r1,r2\n');
fprintf(fid1,'add r3,r4\n');
fprintf(fid1,'sub r5,#1\n');
fprintf(fid1,'b __loop_start\n');
fprintf(fid1,'__loop_end:\n');
%----------------------------------------------------------------------------

%fprintf(fid1,'wait interrupt\n');

fprintf(fid1,'ldro r7,r0,#%d\n',i_addr_offset);
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');

fclose(fid1);

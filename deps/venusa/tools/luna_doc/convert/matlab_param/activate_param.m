function activate_param(filename, funcname)
fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);
fprintf(fid1,'//-------------- connect -----------------\n');
fprintf(fid1,'rst sel=reset,hub,regtab1,regtab2,regtab3,master1,pecore\n');
fprintf(fid1, 'ldm  r0, {r0-r6}\n');

fprintf(fid1,'mov  r7,r0\n');
fprintf(fid1,'lsr  r7,#16\n');
fprintf(fid1,'movh  r6,r7\n');

fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
fprintf(fid1,'mnts sel=pe,row=m0l\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');

fprintf(fid1,'//-------------- master config -----------\n');
fprintf(fid1, 'cmp r5, #0x0808\n');
fprintf(fid1, 'beq __io_rate_1\n');
fprintf(fid1, 'cmp r5, #0x1008\n');
fprintf(fid1, 'beq __io_rate_2\n');
fprintf(fid1, 'cmp r5, #0x2008\n');
fprintf(fid1, 'beq __io_rate_4\n');
fprintf(fid1, 'cmp r5, #0x0810\n');
fprintf(fid1, 'beq __io_rate_1\n');
fprintf(fid1, 'cmp r5, #0x1010\n');
fprintf(fid1, 'beq __io_rate_1\n');
fprintf(fid1, 'cmp r5, #0x2010\n');
fprintf(fid1, 'beq __io_rate_2\n')
fprintf(fid1, 'b __io_rate_1\n');

fprintf(fid1, '__io_rate_4:\n');
fprintf(fid1,'mnts sel=iord,ch0=m1\n');
fprintf(fid1,'mnts sel=mas1,p0=iord0\n');
fprintf(fid1,'mnts sel=pe,row=7\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');
fprintf(fid1, 'mov r8, r0\n');
fprintf(fid1, 'mov r7, r5  // i_precision\n');
fprintf(fid1, 'and r7, #0xff  // i_precision\n');
fprintf(fid1,'mul r7, r2  // i_precision*length\n');
fprintf(fid1, 'add r7, #63\n');
fprintf(fid1, 'lsr r7, #6  // ceil(length * i_precision /inband)\n');
fprintf(fid1, 'movl r12, r7  // cnt0_value\n');
fprintf(fid1,'setrl r13, #1 \n');
fprintf(fid1,'setrh r13, #1 \n');
fprintf(fid1,'setrl r14, #1 \n');
fprintf(fid1,'ares mode=master1,io=0,idle=0,extend=4,step=8\n');
fprintf(fid1, 'b __pe_config\n');

fprintf(fid1, '__io_rate_2:\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
fprintf(fid1,'mnts sel=pe,row=m0l\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');
fprintf(fid1, 'mov r7, r5  // i_precision\n');
fprintf(fid1, 'and r7, #0xff  // i_precision\n');
fprintf(fid1,'mul r7, r2  // i_precision*length\n');
fprintf(fid1, 'add r7, #127\n');
fprintf(fid1, 'lsr r7, #7  // ceil(length * i_precision /inband)\n');
fprintf(fid1, 'movl r8, r7  //S\n');
fprintf(fid1,'setrl r10,#16   //SADDR\n');
fprintf(fid1, 'mov r20, r0\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');
fprintf(fid1, 'b __pe_config\n');

fprintf(fid1, '__io_rate_1:\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p0\n');
fprintf(fid1,'mnts sel=mas0,p0=iord0\n');
fprintf(fid1,'mnts sel=pe,row=m0l\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');
fprintf(fid1, 'mov r7, r5  // i_precision\n');
fprintf(fid1, 'and r7, #0xff  // i_precision\n');
fprintf(fid1,'mul r7, r2  // i_precision*length\n');
fprintf(fid1, 'add r7, #255\n');
fprintf(fid1, 'lsr r7, #8  // ceil(length * i_precision /inband)\n');
fprintf(fid1, 'movl r8, r7  //S\n');
fprintf(fid1,'setrl r10,#32   //SADDR\n');
fprintf(fid1, 'mov r20, r0\n');
fprintf(fid1,'ares mode=master0,sel=select0,chs[0010],sel_row0,cmc[00000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,or,sel_hold,en_from_sour1,sel_en_line0,elf[0000],efcs[00000010]\n');
fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
fprintf(fid1,'ares mode=master0,sel=select3,sel_data_sour4\n');

fprintf(fid1,'//-------------- pe config ---------------\n');
fprintf(fid1, '__pe_config:\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');

fprintf(fid1, 'movl r7, r6\n');
fprintf(fid1, 'cmp r7, #0  // relu\n');
fprintf(fid1, 'beq __relu_constant\n');
fprintf(fid1, 'cmp r7, #1  // prelu\n');
fprintf(fid1, 'beq __prelu_constant\n')
fprintf(fid1, 'b __relux_constant\n');

fprintf(fid1, '__relu_constant:\n');
fprintf(fid1, 'add r3, #0x3f00\n');
fprintf(fid1, 'add r3, #0x8000\n');
fprintf(fid1,'movl r23, r3       // SHIFT_VALUE\n');
fprintf(fid1, 'mov r0, #0 // relux_en\n');
fprintf(fid1, 'b __r26_low_flag\n');

fprintf(fid1, '__prelu_constant:\n');
fprintf(fid1, 'add r4, r3\n');
fprintf(fid1, 'lsl r4, #8\n');
fprintf(fid1, 'add r4, r3\n');
fprintf(fid1, 'add r4, #0x8000\n');
fprintf(fid1,'movl r23, r4       // SHIFT_VALUE\n');
fprintf(fid1, 'mov r0, #0  // relux_en\n');
fprintf(fid1, 'b __r26_low_flag\n');

fprintf(fid1, '__relux_constant:\n');
fprintf(fid1,'movl r8, r4    // CONSTANT  \n');
fprintf(fid1, 'add r3, #0x3f00\n');
fprintf(fid1, 'add r3, #0x8000\n');
fprintf(fid1,'movl r23, r3       // SHIFT_VALUE\n');
fprintf(fid1, 'mov r0, #1  // relux_en\n')

fprintf(fid1, '__r26_low_flag:\n')
fprintf(fid1, 'add r0, #12\n');
fprintf(fid1, 'lsl r0, #8\n');
fprintf(fid1, 'orr r0, #0x5000\n');

fprintf(fid1, 'mov r3, r5\n');
fprintf(fid1, 'lsr r3, #8  // o_precision\n');
fprintf(fid1, 'mov r4, r3\n');
fprintf(fid1, 'cmp r3, #8\n');
fprintf(fid1, 'beq __oprecision_8\n');
fprintf(fid1, 'cmp r3, #16\n');
fprintf(fid1, 'beq __oprecision_16\n');
fprintf(fid1, 'b __oprecision_32\n');

fprintf(fid1, '__oprecision_8:\n');
fprintf(fid1, 'mov r3, #3\n');
fprintf(fid1, 'b __iprecision_part\n');

fprintf(fid1, '__oprecision_16:\n');
fprintf(fid1, 'mov r3, #4\n');
fprintf(fid1, 'b __iprecision_part\n');

fprintf(fid1, '__oprecision_32:\n');
fprintf(fid1, 'mov r3, #5\n');

fprintf(fid1, '__iprecision_part:\n')
fprintf(fid1, 'cmp r5, #0x2008\n');
fprintf(fid1, 'beq __iprecision_8_o32\n');

fprintf(fid1, 'mov r7, r5\n');
fprintf(fid1, 'and r7, #0xff  // i_precision\n');
fprintf(fid1, 'cmp r7, #8\n');
fprintf(fid1, 'beq __iprecision_8\n');
fprintf(fid1, 'cmp r7, #16\n');
fprintf(fid1, 'beq __iprecision_16\n');
fprintf(fid1, 'b __iprecision_32\n');

fprintf(fid1, '__iprecision_8:\n');
fprintf(fid1,'setrl r10, #0x0101     // CONSTANT  \n');
fprintf(fid1,'setrh r10, #0x0101     // CONSTANT  \n');
fprintf(fid1,'mov   r11, r10         // CONSTANT  \n');
fprintf(fid1,'setrl r22, #0x0000     // SIGN_SELC \n');
fprintf(fid1,'setrh r22, #0x4444       // SWICH_MUX mlpx_selc \n');
fprintf(fid1,'setrh r23, #0x0000    // SHIFT_MODE\n');
fprintf(fid1,'setrl r24, #0x5442       // MMAC0\n');
fprintf(fid1,'setrh r24, #0x5442       // MMAC1\n');
fprintf(fid1,'setrl r25, #0x5442       // MMAC2\n');
fprintf(fid1,'setrh r25, #0x5442       // MMAC3\n');
fprintf(fid1, 'orr r0, #0x40 // inband_w*4+phase_mode,sign_mode\n');
fprintf(fid1, 'movl r26, r0\n');
fprintf(fid1, 'mov r4, #0x0000\n');
fprintf(fid1, 'sub r3, #3\n');
fprintf(fid1, 'lsl r3, #4\n');
fprintf(fid1, 'orr r4, r3\n');
fprintf(fid1, 'orr r4, #0x1\n');
fprintf(fid1,'movh r26, r4\n');
fprintf(fid1,'setr  r27, #0x0       // INTEGR LENGTH\n');
fprintf(fid1, 'b __dprc_config\n');

fprintf(fid1, '__iprecision_8_o32:\n');
fprintf(fid1,'setrl r10, #0x0001     // CONSTANT  \n');
fprintf(fid1,'setrh r10, #0x0001     // CONSTANT  \n');
fprintf(fid1,'mov   r11, r10         // CONSTANT  \n');
fprintf(fid1,'setrl r22, #0x0000     // SIGN_SELC \n');
fprintf(fid1,'setrh r22, #0x2424       // SWICH_MUX mlpx_selc \n');
fprintf(fid1,'setrh r23, #0x0010    // SHIFT_MODE\n');
fprintf(fid1,'setrl r24, #0x5542       // MMAC0\n');
fprintf(fid1,'setrh r24, #0x29c3       // MMAC1\n');
fprintf(fid1,'setrl r25, #0x5542       // MMAC2\n');
fprintf(fid1,'setrh r25, #0x29c3       // MMAC3\n');
fprintf(fid1, 'orr r0, #0x11 // inband_w*4+phase_mode,sign_mode\n');
fprintf(fid1, 'movl r26, r0\n');
fprintf(fid1, 'mov r4, #0x0100\n');
fprintf(fid1, 'sub r3, #3\n');
fprintf(fid1, 'lsl r3, #4\n');
fprintf(fid1, 'orr r4, r3\n');
fprintf(fid1, 'orr r4, #0x2\n');
fprintf(fid1,'movh r26, r4\n');
fprintf(fid1,'setr  r27, #0x0       // INTEGR LENGTH\n');
fprintf(fid1, 'b __dprc_config\n');

fprintf(fid1, '__iprecision_16:\n');
fprintf(fid1,'setrl r10, #0x0001     // CONSTANT  \n');
fprintf(fid1,'setrh r10, #0x0001     // CONSTANT  \n');
fprintf(fid1,'mov   r11, r10         // CONSTANT  \n');
fprintf(fid1,'setrl r22, #0x0000     // SIGN_SELC \n');
fprintf(fid1,'setrh r22, #0x2424       // SWICH_MUX mlpx_selc \n');
fprintf(fid1,'setrh r23, #0x0010    // SHIFT_MODE\n');
fprintf(fid1,'setrl r24, #0x5542       // MMAC0\n');
fprintf(fid1,'setrh r24, #0x29c3       // MMAC1\n');
fprintf(fid1,'setrl r25, #0x5542       // MMAC2\n');
fprintf(fid1,'setrh r25, #0x29c3       // MMAC3\n');
fprintf(fid1, 'orr r0, #0x51 // inband_w*4+phase_mode,sign_mode\n');
fprintf(fid1, 'movl r26, r0\n');
fprintf(fid1, 'mov r4, #0x0100\n');
fprintf(fid1, 'sub r3, #3\n');
fprintf(fid1, 'lsl r3, #4\n');
fprintf(fid1, 'orr r4, r3\n');
fprintf(fid1, 'orr r4, #0x2\n');
fprintf(fid1,'movh r26, r4\n');
fprintf(fid1,'setr  r27, #0x0       // INTEGR LENGTH\n');
fprintf(fid1, 'b __dprc_config\n');

fprintf(fid1, '__iprecision_32:\n');
fprintf(fid1,'setrl r10, #0x0001     // CONSTANT  \n');
fprintf(fid1,'setrh r10, #0x0000     // CONSTANT  \n');
fprintf(fid1,'mov   r11, r10         // CONSTANT  \n');
fprintf(fid1,'setrl r22, #0x0000     // SIGN_SELC \n');
fprintf(fid1,'setrh r22, #0x2525       // SWICH_MUX mlpx_selc \n');
fprintf(fid1,'setrh r23, #0x0020    // SHIFT_MODE\n');
fprintf(fid1,'setrl r24, #0x557e       // MMAC0\n');
fprintf(fid1,'setrh r24, #0x29ff       // MMAC1\n');
fprintf(fid1,'setrl r25, #0x557e       // MMAC2\n');
fprintf(fid1,'setrh r25, #0x29ff       // MMAC3\n');
fprintf(fid1, 'orr r0, #0x52 // inband_w*4+phase_mode,sign_mode\n');
fprintf(fid1, 'movl r26, r0\n');
fprintf(fid1, 'mov r4, #0x0100\n');
fprintf(fid1, 'sub r3, #3\n');
fprintf(fid1, 'lsl r3, #4\n');
fprintf(fid1, 'orr r4, r3\n');
fprintf(fid1, 'orr r4, #0x3\n');
fprintf(fid1,'movh r26, r4\n');
fprintf(fid1,'setr  r27, #0x0       // INTEGR LENGTH\n');

fprintf(fid1, '__dprc_config:\n');
fprintf(fid1, 'cmp r5, #0x0808\n')
fprintf(fid1, 'beq __i8o8\n');
fprintf(fid1, 'cmp r5, #0x1008\n');
fprintf(fid1, 'beq __i8o16\n');
fprintf(fid1, 'cmp r5, #0x2008\n');
fprintf(fid1, 'beq __i8o32\n');
fprintf(fid1, 'cmp r5, #0x0810\n');
fprintf(fid1, 'beq __i16o8\n');
fprintf(fid1, 'cmp r5, #0x1010\n');
fprintf(fid1, 'beq __i16o16\n');
fprintf(fid1, 'cmp r5, #0x2010\n');
fprintf(fid1, 'beq __i16o32\n');
fprintf(fid1, 'cmp r5, #0x0820\n');
fprintf(fid1, 'beq __i32o8\n');
fprintf(fid1, 'cmp r5, #0x1020\n');
fprintf(fid1, 'beq __i32o16\n');
fprintf(fid1, 'cmp r5, #0x2020\n');
fprintf(fid1, 'beq __i32o32\n');

fprintf(fid1, '__i8o8:\n');
fprintf(fid1, 'dprc  intgnet=0,comshift=0,outlayer=0,intgnet-mode=4,outlayer-mode=1\n');
fprintf(fid1, 'b __iowr_config\n');

fprintf(fid1, '__i8o16:\n');
fprintf(fid1, 'dprc  intgnet=0,comshift=0,outlayer=0,intgnet-mode=4,outlayer-mode=0\n');
fprintf(fid1, 'b __iowr_config\n');

fprintf(fid1, '__i8o32:\n');
fprintf(fid1, 'dprc  intgnet=0,comshift=0,outlayer=0,intgnet-mode=3,outlayer-mode=0\n');
fprintf(fid1, 'b __iowr_config\n');

fprintf(fid1, '__i16o8:\n');
fprintf(fid1, 'dprc  intgnet=0,comshift=0,outlayer=0,intgnet-mode=3,outlayer-mode=2\n');
fprintf(fid1, 'b __iowr_config\n');

fprintf(fid1, '__i16o16:\n');
fprintf(fid1, 'dprc  intgnet=0,comshift=0,outlayer=0,intgnet-mode=3,outlayer-mode=1\n');
fprintf(fid1, 'b __iowr_config\n');

fprintf(fid1, '__i16o32:\n');
fprintf(fid1, 'dprc  intgnet=0,comshift=0,outlayer=0,intgnet-mode=3,outlayer-mode=0\n');
fprintf(fid1, 'b __iowr_config\n');

fprintf(fid1, '__i32o8:\n');
fprintf(fid1, 'dprc  intgnet=0,comshift=0,outlayer=0,intgnet-mode=2,outlayer-mode=3\n');
fprintf(fid1, 'b __iowr_config\n');

fprintf(fid1, '__i32o16:\n');
fprintf(fid1, 'dprc  intgnet=0,comshift=0,outlayer=0,intgnet-mode=2,outlayer-mode=2\n');
fprintf(fid1, 'b __iowr_config\n');

fprintf(fid1, '__i32o32:\n');
fprintf(fid1, 'dprc  intgnet=0,comshift=0,outlayer=0,intgnet-mode=2,outlayer-mode=1\n');

fprintf(fid1,'//-------------- iowr config -----------------\n');
fprintf(fid1, '__iowr_config:\n')
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
fprintf(fid1, 'mov r20, r1\n');
fprintf(fid1, 'mov r3, r5\n');
fprintf(fid1, 'lsr r3, #8  // o_precision\n');
fprintf(fid1, 'mul r3, r2\n');
fprintf(fid1, 'lsr r3, #3\n');
fprintf(fid1, 'mov r18, r3\n');
fprintf(fid1,'setrl r19,#1    //channel number \n');
fprintf(fid1,'setr  r21,#0    //interval       \n');

fprintf(fid1, 'cmp r5, #0x0808\n')
fprintf(fid1, 'beq __i8o8_bw\n');
fprintf(fid1, 'cmp r5, #0x1008\n');
fprintf(fid1, 'beq __i8o16_bw\n');
fprintf(fid1, 'cmp r5, #0x2008\n');
fprintf(fid1, 'beq __i8o32_bw\n');
fprintf(fid1, 'cmp r5, #0x0810\n');
fprintf(fid1, 'beq __i16o8_bw\n');
fprintf(fid1, 'cmp r5, #0x1010\n');
fprintf(fid1, 'beq __i16o16_bw\n');
fprintf(fid1, 'cmp r5, #0x2010\n');
fprintf(fid1, 'beq __i16o32_bw\n');
fprintf(fid1, 'cmp r5, #0x0820\n');
fprintf(fid1, 'beq __i32o8_bw\n');
fprintf(fid1, 'cmp r5, #0x1020\n');
fprintf(fid1, 'beq __i32o16_bw\n');
fprintf(fid1, 'cmp r5, #0x2020\n');
fprintf(fid1, 'beq __i32o32_bw\n');

fprintf(fid1, '__i8o8_bw:\n');
fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,master0\n');
fprintf(fid1, 'b __bw_set_end\n');

fprintf(fid1, '__i8o16_bw:\n');
fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,master0\n');
fprintf(fid1, 'b __bw_set_end\n');

fprintf(fid1, '__i8o32_bw:\n');
fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'init start-master1,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,master1\n');
fprintf(fid1, 'b __bw_set_end\n');

fprintf(fid1, '__i16o8_bw:\n');
fprintf(fid1,'iowr bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,master0\n');
fprintf(fid1, 'b __bw_set_end\n');

fprintf(fid1, '__i16o16_bw:\n');
fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,master0\n');
fprintf(fid1, 'b __bw_set_end\n');

fprintf(fid1, '__i16o32_bw:\n');
fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,master0\n');
fprintf(fid1, 'b __bw_set_end\n');

fprintf(fid1, '__i32o8_bw:\n');
fprintf(fid1,'iowr bw=64bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,master0\n');
fprintf(fid1, 'b __bw_set_end\n');

fprintf(fid1, '__i32o16_bw:\n');
fprintf(fid1,'iowr bw=128bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,master0\n');
fprintf(fid1, 'b __bw_set_end\n');

fprintf(fid1, '__i32o32_bw:\n');
fprintf(fid1,'iowr bw=256bit,ch3=0,ch2=0,ch1=0,ch0=1\n');
fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
fprintf(fid1,'wait iowr,pe,master0\n');

fprintf(fid1, '__bw_set_end:\n');
%fprintf(fid1, 'mov   r0, #0\n');
%fprintf(fid1, 'bl    lr\n');

fprintf(fid1,'mov r7,r6\n');
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');

fclose(fid1);
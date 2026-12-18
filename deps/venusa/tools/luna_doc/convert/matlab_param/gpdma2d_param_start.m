%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
% r0---chn(0-5)
% r1---src_addr
% r2---dst_addr
% r3---size
% r4---sg_num
% r5---sg_itv
% r6---ds_num
% r7---ds_itv
%--------------------------------------------------------------------
function gpdma2d_param_start(filename, funcname)

fid1= fopen(filename,'w');
fprintf(fid1,'%s:\n', funcname);

%fid1= fopen('./gpdma_start_v0.s','w');
fprintf(fid1,'rst  sel=reset,busrd,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router,iord,hub\n');
fprintf(fid1,'seti dma_mode, sel0=0,sel1=5\n');
fprintf(fid1,'ldro r11,r0,#0\n'); % chn
fprintf(fid1,'andm r11,#0x7fff\n');

fprintf(fid1,'cmp r11, #5\n');
fprintf(fid1,'beq __branch_ch5_wait_idle \n');
fprintf(fid1,'__branch_ch0_wait_idle:\n');
fprintf(fid1,'setr r2, #0x44900200 \n');  % CH0 DMA_SHD_RDY
fprintf(fid1,'setr r3, #0x44900340 \n');  % CH0 DMA_CH_STATUS
fprintf(fid1,'ldro r10, r3, #0 \n');
fprintf(fid1,'cmp r10, #0x1\n');
fprintf(fid1,'bne __branch_ch0_wait_idle \n');
fprintf(fid1,'ldro r10, r2, #0 \n');
fprintf(fid1,'cmp r10, #0\n');
fprintf(fid1,'bne __branch_ch0_wait_idle \n');
fprintf(fid1,'b __branch_dma_start \n');
fprintf(fid1,'__branch_ch5_wait_idle:\n');
fprintf(fid1,'setr r2, #0x44900214 \n');  % CH5 DMA_SHD_RDY
fprintf(fid1,'setr r3, #0x44900354 \n');  % CH5 DMA_CH_STATUS
fprintf(fid1,'ldro r10, r3, #0 \n');
fprintf(fid1,'cmp r10, #0x1\n');
fprintf(fid1,'bne __branch_ch5_wait_idle \n');
fprintf(fid1,'ldro r10, r2, #0 \n');
fprintf(fid1,'cmp r10, #0\n');
fprintf(fid1,'bne __branch_ch5_wait_idle \n');
fprintf(fid1,'__branch_dma_start:\n');

fprintf(fid1,'setr r2, #0x43100034 \n');  % DMA clk
fprintf(fid1,'ldro r3, r2, #0 \n');
fprintf(fid1,'setr r10, #0x10\n');
fprintf(fid1,'orr r10, r3\n');
fprintf(fid1,'str r10, r2\n');

fprintf(fid1,'cmp r11, #0\n');
fprintf(fid1,'beq #20 \n');
% ================chn5====================
fprintf(fid1,'setr r1, #0x44900014 \n');  % CH5 DMA_CTRL
fprintf(fid1,'setr r2, #0x449000B4 \n');  % CH5 DMA_SRC_ADDR
fprintf(fid1,'setr r3, #0x449000D4 \n');  % CH5 DMA_DST_ADDR
fprintf(fid1,'setr r4, #0x449000F4 \n');  % CH5 DMA_BLK_LEN
fprintf(fid1,'setr r5, #0x44900214 \n');  % CH5 DMA_CH_SHD_RDY
fprintf(fid1,'setr r6, #0x44900034 \n');  % CH5 DMA_SRC_GATHER_NUM
fprintf(fid1,'setr r7, #0x44900054 \n');  % CH5 DMA_SRC_GATHER_ITV
fprintf(fid1,'setr r8, #0x44900074 \n');  % CH5 DMA_DST_SCATTER_NUM
fprintf(fid1,'setr r9, #0x44900094 \n');  % CH5 DMA_DST_SCATTER_ITV
fprintf(fid1,'b #19 \n');
% ================chn0====================
fprintf(fid1,'setr r1, #0x44900000 \n');  % CH0 DMA_CTRL
fprintf(fid1,'setr r2, #0x449000A0 \n');  % CH0 DMA_SRC_ADDR
fprintf(fid1,'setr r3, #0x449000C0 \n');  % CH0 DMA_DST_ADDR
fprintf(fid1,'setr r4, #0x449000E0 \n');  % CH0 DMA_BLK_LEN
fprintf(fid1,'setr r5, #0x44900200 \n');  % CH0 DMA_CH_SHD_RDY
fprintf(fid1,'setr r6, #0x44900020 \n');  % CH0 DMA_SRC_GATHER_NUM
fprintf(fid1,'setr r7, #0x44900040 \n');  % CH0 DMA_SRC_GATHER_ITV
fprintf(fid1,'setr r8, #0x44900060 \n');  % CH0 DMA_DST_SCATTER_NUM
fprintf(fid1,'setr r9, #0x44900080 \n');  % CH0 DMA_DST_SCATTER_ITV

fprintf(fid1,'setr r10, #0x19E0C4\n');
fprintf(fid1,'str r10, r1\n');
fprintf(fid1,'ldro r10, r0, #4\n'); % src_addr
fprintf(fid1,'str r10, r2\n');
fprintf(fid1,'ldro r10, r0, #8\n'); % dst_addr
fprintf(fid1,'str r10, r3\n');
fprintf(fid1,'ldro r10, r0, #12\n');  % size
fprintf(fid1,'str r10, r4\n');
fprintf(fid1,'ldro r10, r0, #16\n');  % sg_num
fprintf(fid1,'cmp r10, #0\n');   % en_gpdma2d
fprintf(fid1,'beq #10\n');
fprintf(fid1,'str r10, r6\n');
fprintf(fid1,'ldro r10, r0, #20\n');  % sg_itv
fprintf(fid1,'str r10, r7\n');
fprintf(fid1,'ldro r10, r0, #24\n');  % ds_num
fprintf(fid1,'str r10, r8\n');
fprintf(fid1,'ldro r10, r0, #28\n');  % ds_itv
fprintf(fid1,'str r10, r9\n');
fprintf(fid1,'setr r10, #0x79E0C5\n');
fprintf(fid1,'b #2\n');
fprintf(fid1,'setr r10, #0x19E0C5\n');

fprintf(fid1,'str r10, r1\n');
fprintf(fid1,'setr r10, #0x1\n');
fprintf(fid1,'str r10, r5\n');

% fprintf(fid1,'cmp r11, #5\n');
% fprintf(fid1,'beq #3 \n');
% fprintf(fid1,'wait dma0\n');
% fprintf(fid1,'b #2 \n');
% fprintf(fid1,'wait dma1\n');

%fprintf(fid1,'mov r0, #0\n');
%fprintf(fid1,'bl lr\n');
fprintf(fid1,'ldro r7,r0,#%d\n',0);
fprintf(fid1,'lsr r7,#31\n');
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'bne #3\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'wait interrupt\n');
fprintf(fid1,'mov r0,#0\n');
fprintf(fid1,'b lr\n');


fclose(fid1);











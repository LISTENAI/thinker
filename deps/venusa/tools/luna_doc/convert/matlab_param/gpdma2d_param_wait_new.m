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
% function gpdma2d_param_wait(filename, funcname)

fid1= fopen('./gpdma_wait_v0.s','w');

% fid1= fopen(filename,'w');
% fprintf(fid1,'%s:\n', funcname);

fprintf(fid1,'rst  sel=reset,busrd,master0,slave0,pecore,regtab1,regtab2,regtab3,iowr,router,iord,hub\n');
fprintf(fid1,'seti dma_mode, sel0=0,sel1=5\n');
fprintf(fid1,'ldro r11,r0,#0\n'); % chn
fprintf(fid1,'andm r11,#0x7fff\n');
fprintf(fid1,'cmp r11, #5\n');
% fprintf(fid1,'beq #3 \n');
fprintf(fid1,'beq __cn1_wait_dma_done \n');
fprintf(fid1,'__cn0_wait_dma_done: \n');
fprintf(fid1,'setr r2, #0x44900280 \n');  % CH0 IRQ_RAW_STATUS
fprintf(fid1,'ldro r3, r2, #0 \n');
fprintf(fid1,'and r3,#0x1\n');
fprintf(fid1,'cmp r3, #0\n');
fprintf(fid1,'beq __cn0_wait_dma_done \n');
fprintf(fid1,'setr r2, #0x44900260 \n');  % CH0 IRQ_CLR
fprintf(fid1,'setr r10, #0x1\n');
fprintf(fid1,'str r10, r2\n');
% fprintf(fid1,'wait dma0\n');
% fprintf(fid1,'b #2 \n');
fprintf(fid1,'b __wait_end \n');
fprintf(fid1,'__cn1_wait_dma_done: \n');
fprintf(fid1,'setr r2, #0x44900294 \n');  % CH5 IRQ_RAW_STATUS
fprintf(fid1,'ldro r3, r2, #0 \n');
fprintf(fid1,'and r3,#0x1\n');
fprintf(fid1,'cmp r3, #0\n');
fprintf(fid1,'beq __cn1_wait_dma_done \n');
fprintf(fid1,'setr r2, #0x44900274 \n');  % CH5 IRQ_CLR
fprintf(fid1,'setr r10, #0x1\n');
fprintf(fid1,'str r10, r2\n');
% fprintf(fid1,'wait dma1\n');

fprintf(fid1,'__wait_end: \n');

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











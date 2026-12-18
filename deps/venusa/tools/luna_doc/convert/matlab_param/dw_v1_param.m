%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
infmap_w          = 23;
infmap_h          = 7;
infmap_c          = 13;

stride_w          = 1;
stride_h          = 1;

kernel_w          = 3;
kernel_h          = 3;
kernel_n          = infmap_c;

paddin_wl         = 0;
paddin_wr         = 0;
paddin_ht         = 2;
paddin_hb         = 0;

rscale            = 5;

i_addr            = 0;
o_addr            = 30000;

o_precision       = 32;

bias              = 0;

relu              = 0;
prelu             = 0;
prelu_param       = 0;

bit4_en           = 0;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%% generate NPU asm file %%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%AHB master parameter%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
hprot       = 0*(2^15);%[18:15]
hmasterlock = 0*(2^14);%[14]
huser       = 0*(2^11);%[13:11]
huser_en    = 0*(2^10);%[10]
hburst      = 2*(2^7);%[9:7]  0:signle 1:incr 2:fix4 3:fix8 4:fix16
hburst_len  = 5*(2^0);%[6:0]

ahb_param = hprot + hmasterlock + huser + huser_en + hburst + hburst_len;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%

if(relu)
    cnn_shift_total = (rscale+64)+(63)*2^8+relu*2^15;
else
    cnn_shift_total = (rscale+64)+(rscale+prelu_param+64)*2^8+prelu*2^15;
end

%pe_core config------------------------------------------------------
mask_case = mod(ceil((mod(paddin_wl,8*stride_w))/stride_w),8);

%ow_1st_num  = 8-floor((kernel_w-1-paddin_wl)/stride_w);
ow_1st_num  = mask_case+1;
if(oufmap_w < ow_1st_num)
	ow_first_num = oufmap_w;
    ow_1st_msk   = 2^8-2^(8-ow_1st_num)-(2^(ow_1st_num-oufmap_w)-1)*2^(8-(ow_1st_num-oufmap_w));
else
    ow_first_num = ow_1st_num;
    ow_1st_msk   = 2^8-2^(8-ow_1st_num);
end

ow_minus_1st = oufmap_w - ow_first_num ;

if(mod(ow_minus_1st,8)==0)
    if(ow_minus_1st==0)
	    ow_last_num = 0;
    else
	    ow_last_num = 8;
    end
else
    ow_last_num = mod(ow_minus_1st,8);
end
ow_last_msk = 2^ow_last_num-1;

ow_num = ceil(ow_minus_1st/8);

stride_w_addr = mod(paddin_wl,stride_w);

paddin_hb_real = (oufmap_h-1)*stride_h+kernel_h-paddin_ht-infmap_h;%paddin_hb

%--------master1-------
%if(mod(paddin_ht,2)==1)
if(paddin_ht~=0)
  fmap_addr   = i_addr - infmap_w;
else
  fmap_addr   = i_addr;
end
if(fmap_addr < 0)
  fmap_addr = fmap_addr + 2^32;
end
%AHB master parameter%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
hprot       = 0*(2^15);%[18:15]
hmasterlock = 0*(2^14);%[14]
huser       = 0*(2^11);%[13:11]
huser_en    = 0*(2^10);%[10]
hburst      = 2*(2^7);%[9:7]  0:signle 1:incr 2:fix4 3:fix8 4:fix16
hburst_len  = 5*(2^0);%[6:0]

ahb_param = hprot + hmasterlock + huser + huser_en + hburst + hburst_len;
%--------------------------------------------------------------------
fid1= fopen('./dw_v1.s','w');

fprintf(fid1,'ldro r1, r0, #0\n');

fprintf(fid1,'rst sel=reset,master0,master1,slave0,iord,iowr,busrd,pecore,router,regtab1,regtab2,regtab3,hub\n');

fprintf(fid1,'//================================================\n');
fprintf(fid1,'//load weight\n');
fprintf(fid1,'//================================================\n');
% fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3,hub\n');
fprintf(fid1,'//connect ----------------------------------------\n');

fprintf(fid1,'ldro r2, r1, #272\n'); % data_mem_type：0：sram, 1:flash, 2:psram
fprintf(fid1,'and r2, #0xF \n');
fprintf(fid1,'cmp r2, #0 \n');
fprintf(fid1,'beq #3 \n');
fprintf(fid1,'mnts sel=slv,din=bs\n');
fprintf(fid1,'b #4 \n');
fprintf(fid1,'mnts sel=iord,ch0=m1\n');
fprintf(fid1,'mnts sel=mas1,p0=iord0\n');
fprintf(fid1,'mnts sel=slv,din=m1\n');

fprintf(fid1,'mnts sel=mem,wr=on\n');
fprintf(fid1,'//master1 -----------------------------------------\n');
% fprintf(fid1,'setrl r8, #%d\n',mod(kernel_addr,2^16));
% fprintf(fid1,'setrh r8, #%d\n',floor(kernel_addr/2^16));
% fprintf(fid1,'setrl r12, #%d\n',mod(ceil(infmap_c/8)*kernel_w*ceil(kernel_h/2),2^16));
fprintf(fid1,'ldro r8, r0, #8\n');
fprintf(fid1,'ldro r12, r1, #0\n');

fprintf(fid1,'setrl r13, #1\n');
fprintf(fid1,'setrh r13, #1\n');
fprintf(fid1,'setrl r14, #1\n');

% fprintf(fid1,'ares mode=master1,io=1,idle=0,extend=0,step=16\n');
fprintf(fid1,'ldro r2, r1, #272\n'); % data_mem_type：0：sram, 1:flash, 2:psram
fprintf(fid1,'ldro r3, r1, #276\n');  % bit4_en
fprintf(fid1,'and r2, #0xF \n');
fprintf(fid1,'cmp r2, #0 \n');
fprintf(fid1,'beq #7 \n');
fprintf(fid1,'cmp r3, #4\n');
fprintf(fid1,'beq #3\n');
fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n');
fprintf(fid1,'b #8 \n');
fprintf(fid1,'ares mode=busrd,cfg=0,extend=1,act=0,idle=1,refresh=1,reset=0,mode=1,en=1\n');
fprintf(fid1,'b #6 \n');
fprintf(fid1,'cmp r3, #4\n');
fprintf(fid1,'beq #3\n');
fprintf(fid1,'ares mode=master1,io=1,idle=0,extend=0,step=16\n');
fprintf(fid1,'b #2\n');
fprintf(fid1,'ares mode=master1,io=1,idle=0,extend=1,step=8\n');

fprintf(fid1,'//slave ------------------------------------------\n');
% fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',ceil(infmap_c/8)*kernel_w*ceil(kernel_h/2)*16);
fprintf(fid1,'ldro r18, r1, #8\n');

fprintf(fid1,'setrh r18,#1      //H[15: 0]\n');  
fprintf(fid1,'setrl r19,#1      //C[15: 0]\n');
% fprintf(fid1,'setrh r19,#0      //lm_base_addr\n');
fprintf(fid1,'setrl r20,#4096   //grp_oft_addr0[15: 0]\n');
fprintf(fid1,'dstm0 slave0,mode=normal,blk=0,precision=0\n');
fprintf(fid1,'dstm0 slave0,inband=128bit,outband=128bit\n');
fprintf(fid1,'//------------------------------------------------\n');

fprintf(fid1,'cmp r2, #0 \n');  % data_mem_type：0：sram, 1:flash, 2:psram
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'init start-busrd,start-slave0\n');
fprintf(fid1,'wait busrd,slave0\n');
fprintf(fid1,'b #3 \n');
fprintf(fid1,'init start-master1,start-slave0\n');
fprintf(fid1,'wait master1,slave0\n');

fprintf(fid1,'//================================================\n');
fprintf(fid1,'//load feature map\n');
fprintf(fid1,'//================================================\n');
fprintf(fid1,'//connect ----------------------------------------\n');
fprintf(fid1,'mnts sel=iord,ch0=m1\n');
fprintf(fid1,'mnts sel=mas1,p0=iord0\n');
fprintf(fid1,'mnts sel=slv,din=m1\n');
fprintf(fid1,'mnts sel=mem,wr=on\n');
fprintf(fid1,'//master1 -----------------------------------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
% %fprintf(fid1,'setrl r8, #%d\n',mod(fmap_addr,2^16));
% %fprintf(fid1,'setrh r8, #%d\n',floor(fmap_addr/2^16));
% fprintf(fid1,'setr r8, #%d\n',fmap_addr);
% %fprintf(fid1,'setrl r9, #%d\n',mod(infmap_w,2^16));
% %fprintf(fid1,'setrh r9, #%d\n',floor(infmap_w/2^16));
% fprintf(fid1,'setr r9, #%d\n',infmap_w);
% %fprintf(fid1,'setrl r10, #%d\n',mod(infmap_w,2^16));
% %fprintf(fid1,'setrh r10, #%d\n',floor(infmap_w/2^16));
% fprintf(fid1,'setr r10, #%d\n',infmap_w);
% %if(mod(paddin_ht,2)==1)
% if(paddin_ht~=0)
%  fprintf(fid1,'setrl r13, #%d\n',infmap_h+1);
% else 
%  fprintf(fid1,'setrl r13, #%d\n',infmap_h);
% end
% %fprintf(fid1,'setrl r11, #%d\n',mod(infmap_w*infmap_h,2^16));
% %fprintf(fid1,'setrh r11, #%d\n',floor(infmap_w*infmap_h/2^16));
% fprintf(fid1,'setr r11, #%d\n',infmap_w*infmap_h);

% fprintf(fid1,'setrl r12, #%d\n',ceil(infmap_w/32));
% fprintf(fid1,'setrh r13, #%d\n',2);
% fprintf(fid1,'setrl r14, #%d\n',infmap_c);
fprintf(fid1,'ldro r8, r0, #4\n');
fprintf(fid1,'ldro r9, r1, #16\n');
fprintf(fid1,'ldro r10, r1, #20\n');
fprintf(fid1,'ldro r11, r1, #24\n');
fprintf(fid1,'ldro r12, r1, #28\n');
fprintf(fid1,'ldro r13, r1, #32\n');
fprintf(fid1,'ldro r14, r1, #44\n');

fprintf(fid1,'ares mode=master1,io=0,idle=0,extend=0,step=32\n');
fprintf(fid1,'//slave --------------------------------------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
% fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',infmap_w);
% %if(mod(paddin_ht,2)==1)
% if(paddin_ht~=0)
%   fprintf(fid1,'setrh r18,#%d     //W[15: 0]\n',infmap_h+1);
% else
%   fprintf(fid1,'setrh r18,#%d     //H[15: 0]\n',infmap_h);  
% end
% fprintf(fid1,'setrl r19,#%d     //C[15: 0]\n',infmap_c*2);
fprintf(fid1,'ldro r18, r1, #48\n');
fprintf(fid1,'ldro r19, r1, #60\n');


fprintf(fid1,'setrh r20,#1024   //grp_oft_addr1[15: 0]\n');%
fprintf(fid1,'setrl r21,#2048   //grp_oft_addr2[15: 0]\n');%
fprintf(fid1,'setrh r21,#3072   //grp_oft_addr3[15: 0]\n');%
% fprintf(fid1,'dstm0 slave0,mode=rotate,blk=0,format=0,precision=0,stride=%d\n',floor(stride_w/2));
% fprintf(fid1,'dstm0 slave0,inband=256bit,outband=512bit\n');
fprintf(fid1,'ldro r3, r1, #64\n');%stride_w
fprintf(fid1,'cmp r3, #4\n');
fprintf(fid1,'beq #7\n');
fprintf(fid1,'cmp r3, #2\n');
fprintf(fid1,'beq #3\n');
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=0,format=0,precision=0,stride=%d\n',0);
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=512bit\n');
fprintf(fid1,'b #4\n');
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=0,format=0,precision=0,stride=%d\n',1);
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=512bit\n');
fprintf(fid1,'b #2\n');
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=0,format=0,precision=0,stride=%d\n',2);
fprintf(fid1,'dstm0 slave0,inband=256bit,outband=512bit\n');

fprintf(fid1,'//------------------------------------------------\n');
fprintf(fid1,'init start-master1,start-slave0\n');
fprintf(fid1,'wait slave0\n');

fprintf(fid1,'//================================================\n');
fprintf(fid1,'//Calculation\n');
fprintf(fid1,'//================================================\n');
fprintf(fid1,'//connect -----------------------------------------------\n');
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem\n');
fprintf(fid1,'mnts sel=mem,rd0=on,rd1=on\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');
% if(bias)
%   %if(bias_in_flash)
%   % fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem,p2=bs\n');
%   % fprintf(fid1,'mnts sel=bs,rd=on\n');
%   %else
%     fprintf(fid1,'mnts sel=iord,ch0=m0p2\n'); 
%     fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem,p2=iord0\n');
%   %end
% else 
% fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem\n');
% end 
fprintf(fid1,'ldro r2, r1, #228\n');%is_bias
fprintf(fid1,'cmp r2, #0\n');
fprintf(fid1,'beq #11\n');
fprintf(fid1,'ldro r3, r1, #272\n'); % data_mem_type：0：sram, 1:flash, 2:psram
fprintf(fid1,'and r3, #0xF \n');
fprintf(fid1,'cmp r3, #0 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem,p2=bs\n');
fprintf(fid1,'mnts sel=bs,rd=on\n');
fprintf(fid1,'b #5\n');
fprintf(fid1,'mnts sel=iord,ch0=m0p2\n');
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem,p2=iord0\n');
fprintf(fid1,'b #2\n');
fprintf(fid1,'mnts sel=mas0,p0=mem,p1=mem\n');

fprintf(fid1,'mnts sel=mem,rd0=on,rd1=on\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=iowr,din=pe\n');

% if(bias)
%   %fprintf(fid1,'ares mode=busrd,cfg=1,ahb_param=%d\n',ahb_param);
%   fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=0,reset=0,mode=0,en=1\n');
% else
% end

fprintf(fid1,'cmp r2, #0\n');
fprintf(fid1,'beq #2\n');
fprintf(fid1,'ares mode=busrd,cfg=0,extend=0,act=0,idle=1,refresh=0,reset=0,mode=0,en=1\n');

fprintf(fid1,'////master ------------------------------------------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');

kw_padd_l_ext = mod((stride_w-mod(paddin_wl,stride_w)),stride_w);
if(ceil((kernel_w+kw_padd_l_ext)/(stride_w*8))==ceil((paddin_wl+kw_padd_l_ext)/(8*stride_w)))
    w_padd_l_ext = ceil(paddin_wl/(8*stride_w))-1;
    w_padd_mask = 0;
else
    w_padd_l_ext =ceil(paddin_wl/(8*stride_w));
    w_padd_mask = mod((paddin_wl+kw_padd_l_ext),8*stride_w)~=0;
end

paddin_wl_nor = paddin_wl+kw_padd_l_ext;
kernel_w_nor  = kernel_w + kw_padd_l_ext;

if(mod(infmap_w,8*stride_w)==0)
  iw_remainder = 8*stride_w ;
else
  iw_remainder = mod(infmap_w,8*stride_w);
end

if(mod(kernel_w_nor,8*stride_w)==0)
  kw_remainder = 8*stride_w;
else
  kw_remainder = mod(kernel_w_nor,8*stride_w);
end

paddin_wr_nor = oufmap_w*stride_w + kernel_w - stride_w - infmap_w - paddin_wl ;

if(iw_remainder + paddin_wr_nor <= kw_remainder)
  w_padd_r_ext = 0;
else
  w_padd_r_ext = ceil((iw_remainder + paddin_wr_nor -kw_remainder)/(8*stride_w));
end

c_map_cnt0 =  0;
xc_map_cnt1 = 0;
kw_map_cnt4 = kernel_w+kw_padd_l_ext;
xkw_map_cnt5= 4;%3-mod(kernel_w-1,3);
kh_map_cnt2 = ceil(kernel_h/2);  %kernel_h -> ceil(kernel_h/2)
xkh_map_cnt3= 1;
% w_map_cnt6  = ceil(ceil(infmap_w/stride_w)/4)+w_modify;
w_map_cnt6=ceil((oufmap_w-1-ceil(paddin_wl/stride_w))/8)+1+w_padd_l_ext;
xw_map_cnt7 = 0;
h_map_cnt8  = oufmap_h;
xh_map_cnt9 = 16;
if(infmap_c<=4)
        g_map_cnt10 = 1;  %for venusa 1 cnn period calc four kernel
else
        g_map_cnt10 = 2;  %for venusa 1 cnn period calc four kernel
end    
%g_map_cnt10 = ceil(kernel_n/4)+1;  %for venusa 1 cnn period calc four kernel
xg_map_cnt11 = 0;
if(infmap_c<=8)
        gs_map_cnt12 = 1;  
else
        gs_map_cnt12 = ceil(kernel_n/8);  
end
xgs_map_cnt13= 0;

c_stride_inf = 0 ;
c_stride_ker = 0 ;

kw_stride_inf = ceil(infmap_c/4); %ignore



%kw_stride_ker = 1;
kw_stride_ker = ceil(infmap_c/8);
kh_stride_inf = ceil(infmap_c/4)*ceil(infmap_w/8/stride_w)*stride_w*2;  %1 -> 2
kh_stride_ker = kernel_w*ceil(infmap_c/8); 
w_stride_inf  = ceil(infmap_c/4)*stride_w;
w_stride_ker = 0;
h_stride_inf = ceil(infmap_c/4)*ceil(infmap_w/8/stride_w)*stride_w*stride_h;%ceil(stride_h/2)*2;
h_stride_ker = 0;%ignore
g_stride_inf = 1;
g_stride_ker = 0;
gs_stride_inf = 2; 
gs_stride_ker = 1;

if(w_padd_l_ext==0 && paddin_ht==0)
    inf_base_addr = 0;
else
        if(paddin_ht==0)
                inf_base_addr = 2^32 - w_padd_l_ext * ceil(infmap_c/4) * stride_w ;
        else
                inf_base_addr = 2^32 - w_padd_l_ext * ceil(infmap_c/4) * stride_w - (paddin_ht-1)*kh_stride_inf/2;
        end
end
if(kw_padd_l_ext==0)
    ker_base_addr = 0;
else
    ker_base_addr = 2^32 - kw_padd_l_ext * ceil(infmap_c/8);
end

% fprintf(fid1,'setrl r8, #%d   //S+T\n',  c_map_cnt0);
% fprintf(fid1,'setrh r8, #%d   //S+T\n', xc_map_cnt1);
% fprintf(fid1,'setrl r9, #%d   //R+W\n', kh_map_cnt2);
% fprintf(fid1,'setrh r9, #%d   //R+W\n',xkh_map_cnt3);
fprintf(fid1,'ldro r8, r1, #68\n');
fprintf(fid1,'ldro r9, r1, #72\n');

fprintf(fid1,'ares mode=master0,sel=select0,chs[1111],sel_row0,cmc[01000100],ces[00]\n');
% fprintf(fid1,'setrl r8, #%d   //S+T\n', kw_map_cnt4);
% fprintf(fid1,'setrh r8, #%d   //S+T\n',xkw_map_cnt5);
% fprintf(fid1,'setrl r9, #%d   //R+W\n',  w_map_cnt6);
% fprintf(fid1,'setrh r9, #%d   //R+W\n', xw_map_cnt7);
fprintf(fid1,'ldro r8, r1, #76\n');
fprintf(fid1,'ldro r9, r1, #80\n');

fprintf(fid1,'ares mode=master0,sel=select0,chs[1111],sel_row1,cmc[01000100],ces[00]\n');
% fprintf(fid1,'setrl r8, #%d   //S+T\n', h_map_cnt8 );
% fprintf(fid1,'setrh r8, #%d   //S+T\n',xh_map_cnt9 );
% fprintf(fid1,'setrl r9, #%d   //R+W\n', g_map_cnt10);
% fprintf(fid1,'setrh r9, #%d   //R+W\n',xg_map_cnt11);
fprintf(fid1,'ldro r8, r1, #84\n');
fprintf(fid1,'ldro r9, r1, #88\n');

fprintf(fid1,'ares mode=master0,sel=select0,chs[1111],sel_row2,cmc[01000100],ces[00]\n');
% fprintf(fid1,'setrl r8, #%d   //S+T\n', gs_map_cnt12);
% fprintf(fid1,'setrh r8, #%d   //S+T\n',xgs_map_cnt13);
% fprintf(fid1,'setrl r9, #%d   //R+W\n', 0);
% fprintf(fid1,'setrh r9, #%d   //R+W\n', 0);
fprintf(fid1,'ldro r8, r1, #92\n');
fprintf(fid1,'ldro r9, r1, #96\n');

fprintf(fid1,'ares mode=master0,sel=select0,chs[1111],sel_row3,cmc[01000100],ces[00]\n');
fprintf(fid1,'ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line1,elf[0001],efcs[10101010]\n');
fprintf(fid1,'ares mode=master0,sel=select1,sel_hold,or,en_from_sour1,sel_en_line3,elf[0001],efcs[10101010]\n');
%%%% infmap P1 address %%%%%
% fprintf(fid1,'setrl r10,#%d     \n', c_stride_inf);
% fprintf(fid1,'setrl r11,#%d     \n',kh_stride_inf);
% fprintf(fid1,'setrl r12,#%d     \n',kw_stride_inf);
% fprintf(fid1,'setrl r13,#%d     \n', w_stride_inf);
fprintf(fid1,'ldro r10, r1, #108\n');
fprintf(fid1,'mov r11, r10\n');
fprintf(fid1,'setrh r10, #0\n');
fprintf(fid1,'lsr r11, #16\n');
fprintf(fid1,'ldro r12, r1, #112\n');
fprintf(fid1,'mov r13, r12\n');
fprintf(fid1,'setrh r12, #0\n');
fprintf(fid1,'lsr r13, #16\n');

fprintf(fid1,'setrl r19,#%d     //P1-lensel\n',3);
% fprintf(fid1,'setrl r20,#%d     //P10-BASEADDR\n',mod(   0+mod(inf_base_addr,2^16),2^16));
% fprintf(fid1,'setrh r20,#%d     //P11-BASEADDR\n',mod(1024+mod(inf_base_addr,2^16),2^16));   
% fprintf(fid1,'setrl r21,#%d     //P12-BASEADDR\n',mod(2048+mod(inf_base_addr,2^16),2^16));
% fprintf(fid1,'setrh r21,#%d     //P13-BASEADDR\n',mod(3072+mod(inf_base_addr,2^16),2^16));
fprintf(fid1,'ldro r20, r1, #116\n');
fprintf(fid1,'ldro r21, r1, #124\n');

fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[01010101]\n');
% fprintf(fid1,'setrl r10,#%d     \n',  h_stride_inf);
% fprintf(fid1,'setrl r11,#%d     \n',  g_stride_inf);
% fprintf(fid1,'setrl r12,#%d     \n', gs_stride_inf);
% fprintf(fid1,'setrl r13,#%d     \n', 0);
fprintf(fid1,'ldro r10, r1, #132\n');
fprintf(fid1,'mov r11, r10\n');
fprintf(fid1,'setrh r10, #0\n');
fprintf(fid1,'lsr r11, #16\n');
fprintf(fid1,'ldro r12, r1, #136\n');
fprintf(fid1,'mov r13, r12\n');
fprintf(fid1,'setrh r12, #0\n');
fprintf(fid1,'lsr r13, #16\n');

fprintf(fid1,'ares mode=master0,sel=select2,sel_port1,sel_high8,sel_master_over0,eac[0000],cas[00010101]\n');

%%%% infmap P0 address %%%%
% fprintf(fid1,'setrl r10,#%d     \n', c_stride_ker);
% fprintf(fid1,'setrl r11,#%d     \n',kh_stride_ker);
% fprintf(fid1,'setrl r12,#%d     \n',kw_stride_ker);
% fprintf(fid1,'setrl r13,#%d     \n', w_stride_ker);
fprintf(fid1,'ldro r10, r1, #140\n');
fprintf(fid1,'mov r11, r10\n');
fprintf(fid1,'setrh r10, #0\n');
fprintf(fid1,'lsr r11, #16\n');
fprintf(fid1,'ldro r12, r1, #144\n');
fprintf(fid1,'mov r13, r12\n');
fprintf(fid1,'setrh r12, #0\n');
fprintf(fid1,'lsr r13, #16\n');

fprintf(fid1,'setrl r19,#%d     //P0-lensel\n',1);
% fprintf(fid1,'setrl r20,#%d     //P00-BASEADDR\n',mod(4096+mod(ker_base_addr,2^16),2^16));
% %fprintf(fid1,'setrh r20,#%d     //P01-BASEADDR\n',mod(5120+mod(ker_base_addr,2^16),2^16));
fprintf(fid1,'ldro r20, r1, #148\n');

fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_low8,sel_master_over12,eac[0000],cas[01010101]\n');
% fprintf(fid1,'setrl r10,#%d     \n', h_stride_ker);
% fprintf(fid1,'setrl r11,#%d     \n', g_stride_ker);
% fprintf(fid1,'setrl r12,#%d     \n',gs_stride_ker);
% fprintf(fid1,'setrl r13,#%d     \n', 0);
% fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(bias_addr,2^16));
% fprintf(fid1,'setrh r14,#%d                \n',floor(bias_addr/2^16));
% %fprintf(fid1,'setrl r17,#%d     \n',1+bias*2^13+shift_per_ch_en*2^15);
% fprintf(fid1,'setrl r17,#%d     \n',6+kernel_h*2^8+bias*2^13);
% fprintf(fid1,'setrh r17,#%d     \n',3*2+10*2^6);
% fprintf(fid1,'setrl r18,#%d     \n',kernel_w_nor+ log2(stride_w)*2^4+ log2(stride_h)*2^6+  paddin_wl_nor*2^8+ paddin_ht*2^12);
% fprintf(fid1,'setrh r18,#%d     \n',(kernel_h-paddin_hb_real-1)*2^2+ w_padd_l_ext*2^8+ w_padd_r_ext*2^10+ kw_padd_l_ext*2^13+ w_padd_mask*2^15);
fprintf(fid1,'ldro r10, r1, #152\n');
fprintf(fid1,'mov r11, r10\n');
fprintf(fid1,'setrh r10, #0\n');
fprintf(fid1,'lsr r11, #16\n');
fprintf(fid1,'ldro r12, r1, #156\n');
fprintf(fid1,'mov r13, r12\n');
fprintf(fid1,'setrh r12, #0\n');
fprintf(fid1,'lsr r13, #16\n');
fprintf(fid1,'ldro r14, r0, #12\n');
fprintf(fid1,'ldro r17, r1, #160\n');
fprintf(fid1,'ldro r18, r1, #164\n');
fprintf(fid1,'setrh r17,#%d     \n',3*2+10*2^6);

fprintf(fid1,'ares mode=master0,sel=select2,sel_port0,sel_high8,sel_master_over12,eac[0000],cas[00010101]\n');

fprintf(fid1,'setrl r15,#%d                \n',0*16+0*4+1);
fprintf(fid1,'ares mode=master0,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour4,sel_dp1\n');
% fprintf(fid1,'setrh r16,#%d            \n',(log2(stride_w)+2)*2^8+2+32);% R rshift 32bit
% if(stride_w~=1)
%     fprintf(fid1,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour4,sel_dp1\n');
% else
%     fprintf(fid1,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour4,sel_dp1\n');
% end
fprintf(fid1,'ldro r16, r1, #176\n');
fprintf(fid1,'ares mode=master0,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour4,sel_dp1\n');

%fprintf(fid1,'setrl r17,#0x0200            \n');% R rshift 32bit
%fprintf(fid1,'ares mode=master0,sel=select3,rcils[0100],sel_counter_line2,sel_data_sour4,sel_dp0\n');

fprintf(fid1,'setrh r16,#0x0000            \n');% R rshift 32bit
fprintf(fid1,'setrl r17,#0x0200            \n');% R rshift 32bit
%fprintf(fid1,'setrl r15,#%d                \n',0);
%fprintf(fid1,'setrl r16,#0x0004            \n');% S rshift 64bit
% fprintf(fid1,'setrl r17,#%d                \n',1+mod(kernel_w_nor,8)*2^3+log2(stride_w)*2^6+log2(stride_h)*2^8+mod(paddin_wl_nor,8)*2^10+bias*2^13+shift_per_ch_en*2^15);
% fprintf(fid1,'setrh r17,#%d                \n',(kernel_h-paddin_hb_real-1)*2^3+paddin_ht+8*2^6);
% fprintf(fid1,'setrl r18,#%d                \n',floor(kernel_w_nor/8)*2^8+floor(paddin_wl_nor/8)*2^10);
% fprintf(fid1,'setrh r18,#%d                \n',w_padd_l_ext*2^14+w_padd_mask*2^11+kw_padd_l_ext*2^10);

fprintf(fid1,'ares mode=master0,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour4,sel_dp0,dcl4\n');
fprintf(fid1,'ares mode=master0,sel=select3,rcils[0100],sel_counter_line2,sel_data_sour4,sel_dp0,dcl4\n');
fprintf(fid1,'//------------------ pe config -------------------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
% fprintf(fid1,'setrl r21, #0x%x                   \n',ow_last_msk*2^8+ow_1st_msk);
% fprintf(fid1,'setrh r21, #0x%x       // OUT_W_NUM\n',ow_num);
% fprintf(fid1,'setrl r23, #0x%x       // SHIFT_VALUE \n',cnn_shift_total);
fprintf(fid1,'ldro r8, r1, #180\n');
fprintf(fid1,'ldro r21, r1, #184\n');
fprintf(fid1,'ldro r23, r1, #188\n');
fprintf(fid1,'setrh r23, #0x0010     // SHIFT_MODE  \n');

fprintf(fid1,'setrl r24, #0x0011     // MMAC0\n');
fprintf(fid1,'setrh r24, #0x0022     // MMAC1\n');
fprintf(fid1,'setrl r25, #0x0044     // MMAC2\n');
fprintf(fid1,'setrh r25, #0x0088     // MMAC3\n');
fprintf(fid1,'setrl r26, #0x0084     // SIGN_DET\n');    
% fprintf(fid1,'setrh r26, #0x00%xA    // OUTPUT FORMAT\n',log2(o_precision)-3);
% fprintf(fid1,'setrl r27, #%d         // INTEGR LENGTH\n',mod(ceil(infmap_c/8)*kernel_h-1,2^16));
% fprintf(fid1,'setrh r27, #%d         // INTEGR LENGTH\n',floor((ceil(infmap_c/8)*kernel_h-1)/2^16));
% fprintf(fid1,'dprc  intgnet=1,comshift=3,outlayer=0,intgnet-mode=1,outlayer-mode=%d\n',5-log2(o_precision));
fprintf(fid1,'ldro r26, r1, #192\n');
fprintf(fid1,'ldro r27, r1, #196\n');
fprintf(fid1,'ldro r3, r1, #280\n');  %o_precision
fprintf(fid1,'cmp r3, #32\n');
fprintf(fid1,'beq #7\n');
fprintf(fid1,'cmp r3, #16\n');
fprintf(fid1,'beq #3\n');
fprintf(fid1,'dprc  intgnet=1,comshift=3,outlayer=0,intgnet-mode=1,outlayer-mode=%d\n',2);
fprintf(fid1,'b #4\n');
fprintf(fid1,'dprc  intgnet=1,comshift=3,outlayer=0,intgnet-mode=1,outlayer-mode=%d\n',1);
fprintf(fid1,'b #2\n');
fprintf(fid1,'dprc  intgnet=1,comshift=3,outlayer=0,intgnet-mode=1,outlayer-mode=%d\n',0);

fprintf(fid1,'//---------------- iow config -----------------\n');
fprintf(fid1,'rst sel=reset,regtab1,regtab2,regtab3\n');
% fprintf(fid1,'setrl r20,#%d    //address low  16bit\n',mod(o_addr,2^16));
% fprintf(fid1,'setrh r20,#%d    //address high 16bit\n',floor(o_addr/2^16));
% fprintf(fid1,'setr r20,#%d    //address high 16bit\n',o_addr);
% fprintf(fid1,'setrl r18,#%d    //channel length low  16bit\n', mod(oufmap_w*oufmap_h*o_precision/8,2^16));
% fprintf(fid1,'setrh r18,#%d    //channel length high 16bit\n',floor(oufmap_w*oufmap_h*o_precision/8/2^16));
% fprintf(fid1,'setr r18,#%d    //channel length high 16bit\n',oufmap_w*oufmap_h*o_precision/8);
% fprintf(fid1,'setrl r19,#%d    //channel number\n',kernel_n);
% fprintf(fid1,'setrl r21,#%d    //interval low  16bit\n'  ,mod(oufmap_w*oufmap_h*o_precision/8,2^16));
% fprintf(fid1,'setrh r21,#%d    //interval high 16bit\n',floor(oufmap_w*oufmap_h*o_precision/8/2^16));
% fprintf(fid1,'setr r21,#%d    //interval high 16bit\n',oufmap_w*oufmap_h*o_precision/8);
% fprintf(fid1,'iowr bw=%dbit,ch3=1,ch2=1,ch1=1,ch0=1\n',o_precision*8);
fprintf(fid1,'ldro r20, r0, #16\n');
fprintf(fid1,'ldro r18, r1, #200\n');
fprintf(fid1,'ldro r19, r1, #212\n');
fprintf(fid1,'ldro r21, r1, #220\n');
fprintf(fid1,'ldro r3, r1, #280\n');    %o_precision
fprintf(fid1,'cmp r3, #32\n');
fprintf(fid1,'beq #7\n');
fprintf(fid1,'cmp r3, #16\n');
fprintf(fid1,'beq #3\n');
fprintf(fid1,'iowr bw=%dbit,ch3=1,ch2=1,ch1=1,ch0=1\n',64);
fprintf(fid1,'b #4\n');
fprintf(fid1,'iowr bw=%dbit,ch3=1,ch2=1,ch1=1,ch0=1\n',128);
fprintf(fid1,'b #2\n');
fprintf(fid1,'iowr bw=%dbit,ch3=1,ch2=1,ch1=1,ch0=1\n',256);

% fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
% fprintf(fid1,'wait master0,pe,iowr\n');
% fprintf(fid1,'wait interrupt\n');

fprintf(fid1,'ldro r3, r1, #272\n'); % data_mem_type：0：sram, 1:flash, 2:psram
fprintf(fid1,'and r3, #0xF \n');
fprintf(fid1,'cmp r3, #0 \n');
fprintf(fid1,'beq #4 \n');
fprintf(fid1,'init start-master0,start-pe,start-iowr,start-busrd\n');
fprintf(fid1,'wait master0,pe,iowr,busrd\n');
fprintf(fid1,'b #5\n');
fprintf(fid1,'init start-master0,start-pe,start-iowr\n');
fprintf(fid1,'wait master0,pe,iowr\n');

fprintf(fid1,'mov r0, #0\n');
fprintf(fid1,'bl lr\n');

fclose(fid1);





%%%%%%%%%%%%%%%%%%%%%%
%% parameter config %%
%%%%%%%%%%%%%%%%%%%%%%
infmap_w          = 12;
infmap_h          = 36;
infmap_c          = 12;

oufmap_w          =  22;
oufmap_h          =  36;

stride_w_d        = 2;
stride_h_d        = 1;

stride_w          =  1;
stride_h          =  1;

kernel_w          = 4;
kernel_h          = 6;
kernel_n          = 3;

paddin_wl         = 0;
paddin_wr         = 1;
paddin_ht         = 1;
paddin_hb         = 4;


rscale            = 0;

i_addr            = 0x30000 ;
o_addr            = 0x39400 ;
kernel_addr       = 0x35000 ;
bias_addr         = 0x37000;

o_precision       = 32;

bias              = 0;
relu              = 0;
prelu             = 0;
prelu_param       = 0;

bit4_en           = 0;

shift_per_ch_en   = 0;

loop_num		  = 2;


%%%%%%%%%%%%% generate mva config file %%%%%%%%%%%%%%%%%%%%%%%
%[oufmap_h,oufmap_w,oufmap_c] = size(oufmap_result);

infmap_h_all   = infmap_h;
oufmap_h_all   = oufmap_h;

infmap_h       = infmap_h_all/loop_num;

paddin_ht_1st = paddin_ht;

if(kernel_h==1)
  overlap_num = 0;
  paddin_ht   = stride_h_d-1;
else
	if((kernel_h-stride_h_d==1) || (kernel_h<=stride_h_d))
  		overlap_num = 1;
  		paddin_ht   = kernel_h-2;
	else
		if((kernel_h-2*stride_h_d==1) || (kernel_h<=2*stride_h_d))
  			overlap_num = 2;
  			paddin_ht   = kernel_h-stride_h_d-2;
		else
			if((kernel_h-3*stride_h_d==1) || (kernel_h<=3*stride_h_d))
  				overlap_num = 3;
  				paddin_ht   = kernel_h-2*stride_h_d-2;
			else
  				overlap_num = 4;
  				paddin_ht   = kernel_h-3*stride_h_d-2;
			end
		end
	end
end

infmap_h_1st   = infmap_h;
infmap_h       = infmap_h + overlap_num;

i_addr_inc_1st = infmap_w*(infmap_h_1st-overlap_num);
i_addr_inc     = infmap_w*(infmap_h_1st);

oufmap_h_1st   = (infmap_h_1st-1)*stride_h_d+1+paddin_ht_1st      -kernel_h+1;
oufmap_h       = (infmap_h    -1)*stride_h_d+1+paddin_ht          -kernel_h+1;
oufmap_h_last  = (infmap_h    -1)*stride_h_d+1+paddin_ht+paddin_hb-kernel_h+1;

o_addr_inc_1st  = oufmap_w*oufmap_h_1st*o_precision/8;
o_addr_inc      = oufmap_w*oufmap_h*o_precision/8;


if(relu)
    cnn_shift_total = (rscale+64)+(63)*2^8+relu*2^15;
else
    cnn_shift_total = (rscale+64)+(rscale+prelu_param+64)*2^8+prelu*2^15;
end

%pe_core config------------------------------------------------------
mask_case = mod(ceil((mod(paddin_wl,4*1))/1),4);

switch mask_case
  case 0
    ow_1st_num = 1;
    ow_1st_msk = 8;
    switch(oufmap_w)
      case 1
        ow_msk = 8;
      otherwise
        ow_msk = 0;
    end
  case 1
    ow_1st_num = 2;
    ow_1st_msk = 12;
    switch(oufmap_w)
      case 1
        ow_msk = 4;
      case 2
        ow_msk = 12;
      otherwise
        ow_msk = 0;
    end
  case 2
    ow_1st_num = 3;
    ow_1st_msk = 14;
    switch(oufmap_w)
      case 1
        ow_msk = 2;
      case 2
        ow_msk = 6;
      case 3
        ow_msk = 14;
      otherwise
        ow_msk = 0;
    end
  case 3
    ow_1st_num = 4;
    ow_1st_msk = 15;
    switch(oufmap_w)
      case 1
        ow_msk = 1;
      case 2
        ow_msk = 3;
      case 3
        ow_msk = 7;
      case 4
        ow_msk = 15;
      otherwise
        ow_msk = 0;
    end
end




if(oufmap_w < ow_1st_num)
	ow_first_num = oufmap_w;
else
    ow_first_num = ow_1st_num;
end

ow_minus_1st = oufmap_w - ow_first_num ;

if(mod(ow_minus_1st,4)==0)
	ow_last_num = 4;
else
    ow_last_num = mod(ow_minus_1st,4);
end

ow_num = ceil(ow_minus_1st/4);


%--------------------------------------------------------------------


fid1= fopen('./test.s','w');
fprintf(fid1,'//================================================\n');
fprintf(fid1,'//load weight\n');
fprintf(fid1,'//================================================\n');
fprintf(fid1,'//connect ----------------------------------------\n');
fprintf(fid1,'mnts sel=p-rd0,rd=iord0\n');
fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0\n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0\n');
fprintf(fid1,'mnts sel=slv0,din=m0l\n');
fprintf(fid1,'mnts sel=grp4,lmwr=s0_0\n');
fprintf(fid1,'mnts sel=grp5,lmwr=s0_1\n');
fprintf(fid1,'//memory -----------------------------------------\n');
fprintf(fid1,'memc  mode=1,access=1,grp4=1,grp5=1\n');
fprintf(fid1,'//master -----------------------------------------\n');
fprintf(fid1,'setrl r8, #%d   //C0\n',  mod(ceil(infmap_c/8)*kernel_w*kernel_h*ceil(kernel_n/2)*2,256));
fprintf(fid1,'setrl r9, #%d   //C0\n',floor(ceil(infmap_c/8)*kernel_w*kernel_h*ceil(kernel_n/2)*2/256));
fprintf(fid1,'ares mode=master,sel=select0,chs[0000],sel_row0,cmc[0000],ces[00000000]\n');
if(bit4_en)
    fprintf(fid1,'setrl r10,#4   //SADDR\n');
else
    fprintf(fid1,'setrl r10,#8   //SADDR\n');
end
fprintf(fid1,'setrl r11,#0   //SADDR\n' );
fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(kernel_addr,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(kernel_addr/2^16));
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over0,eac[0000],cas[00000001]\n');
if(bit4_en)
    fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over8,eac[0000],cas[00000001]\n');
end
fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour1\n');
fprintf(fid1,'//slave ------------------------------------------\n');
fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',ceil(infmap_c/8)*kernel_w*kernel_h*ceil(kernel_n/2)*16);
fprintf(fid1,'setrh r18,#0      //W[31:16]\n');
fprintf(fid1,'setrl r19,#1      //H[15: 0]\n');
fprintf(fid1,'setrh r19,#0      //H[31:16]\n');
fprintf(fid1,'setrl r20,#1      //C[15: 0]\n');
fprintf(fid1,'setrh r20,#0      //C[31:16]\n');
fprintf(fid1,'setrl r21,#0      //local memory base address\n');
fprintf(fid1,'setrh r21,#0      //pool stride\n');
fprintf(fid1,'dstm0 slave0,mode=normal,precision=0\n');
fprintf(fid1,'dstm0 slave0,inband=64bit,outband=128bit\n');
fprintf(fid1,'//------------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait slave0\n');


fprintf(fid1,'//================================================\n');
fprintf(fid1,'//load feature map\n');
fprintf(fid1,'//================================================\n');
%------- big_cnn -------
fprintf(fid1,'mov r0,#1\n'                          );

fprintf(fid1,'movl r1,#%d\n',mod(i_addr,2^16)       );
fprintf(fid1,'movh r1,#%d\n',floor(i_addr/2^16)     );

fprintf(fid1,'movl r2,#%d\n',mod(i_addr_inc_1st,2^16)   );
fprintf(fid1,'movh r2,#%d\n',floor(i_addr_inc_1st/2^16) );

fprintf(fid1,'movl r3,#%d\n',mod(i_addr_inc,2^16)       );
fprintf(fid1,'movh r3,#%d\n',floor(i_addr_inc/2^16)     );

fprintf(fid1,'movl r4,#%d\n',mod(o_addr,2^16)       );
fprintf(fid1,'movh r4,#%d\n',floor(o_addr/2^16)     );

fprintf(fid1,'movl r5,#%d\n',mod(o_addr_inc_1st,2^16)   );
fprintf(fid1,'movh r5,#%d\n',floor(o_addr_inc_1st/2^16) );

fprintf(fid1,'movl r6,#%d\n',mod(o_addr_inc,2^16)   );
fprintf(fid1,'movh r6,#%d\n',floor(o_addr_inc/2^16) );

fprintf(fid1,'mov r7,#%d\n',loop_num                );
fprintf(fid1,'__loop_load_feature:\n'                );
fprintf(fid1,'rst sel=reset,master0,pecore,regtab1,regtab2,regtab3,router\n');
%----------------------------------------------------------------------
fprintf(fid1,'//connect ----------------------------------------\n');
fprintf(fid1,'mnts sel=p-rd0,rd=iord0\n');
fprintf(fid1,'mnts sel=io-rd0,inside=m0p0,outside=prd0\n');
fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0\n');
fprintf(fid1,'mnts sel=slv0,din=m0l\n');
fprintf(fid1,'mnts sel=grp0,lmwr=s0_0\n');
fprintf(fid1,'mnts sel=grp1,lmwr=s0_1\n');
fprintf(fid1,'mnts sel=grp2,lmwr=s0_2\n');
fprintf(fid1,'mnts sel=grp3,lmwr=s0_3\n');
fprintf(fid1,'//memory -----------------------------------------\n');
fprintf(fid1,'memc  mode=1,access=1,grp0=1,grp1=1,grp2=1,grp3=1\n');
fprintf(fid1,'//master -----------------------------------------\n');
%------- big_cnn -------
%fprintf(fid1,'setrh r8, #%d   //C2\n',mod(infmap_h,256));
%fprintf(fid1,'setrh r9, #%d   //C2\n',floor(infmap_h/256));

fprintf(fid1,'setrh r8, #%d   //C2\n',mod(infmap_h_all,256));
fprintf(fid1,'setrh r9, #%d   //C2\n',floor(infmap_h_all/256));
fprintf(fid1,'cmp r0,#%d\n',loop_num);
fprintf(fid1,'beq __input_h_branch0_end\n');
fprintf(fid1,'setrh r8, #%d   //C2\n',mod(infmap_h_1st,256));
fprintf(fid1,'setrh r9, #%d   //C2\n',floor(infmap_h_1st/256));
fprintf(fid1,'cmp r7,#%d\n',loop_num);
fprintf(fid1,'beq __input_h_branch0_end\n');
fprintf(fid1,'setrh r8, #%d   //C2\n',mod(infmap_h,256));
fprintf(fid1,'setrh r9, #%d   //C2\n',floor(infmap_h/256));
fprintf(fid1,'__input_h_branch0_end:\n');
%----------------------------------------------------------------------

fprintf(fid1,'setrl r8, #%d   //C0\n',mod(ceil(infmap_w/8),256));
fprintf(fid1,'setrl r9, #%d   //C0\n',floor(ceil(infmap_w/8)/256));
fprintf(fid1,'ares mode=master,sel=select0,chs[0000],sel_row0,cmc[0000],ces[00000000]\n');
fprintf(fid1,'setrl r8, #%d   //C4\n',mod(infmap_c,256));
fprintf(fid1,'setrh r8, #%d   //C6\n',0);
fprintf(fid1,'setrl r9, #%d   //C4\n',floor(infmap_c/256));
fprintf(fid1,'setrh r9, #%d   //C6\n',0);
fprintf(fid1,'ares mode=master,sel=select0,chs[0000],sel_row1,cmc[0000],ces[00000000]\n');
fprintf(fid1,'setrl r10,#8   //SADDR\n');
fprintf(fid1,'setrh r10,#%d  //SADDR\n',mod(infmap_w,256));

%------- big_cnn -------
%fprintf(fid1,'setrl r11,#%d  //SADDR\n',mod(infmap_w*infmap_h,256));
fprintf(fid1,'setrl r11,#%d  //SADDR\n',mod(infmap_w*infmap_h_all,256));
%----------------------------------------------------------------------

fprintf(fid1,'setrh r11,#0   //SADDR\n');
fprintf(fid1,'setrl r12,#0   //SADDR\n');
fprintf(fid1,'setrh r12,#%d  //SADDR\n',floor(infmap_w/256));

%------- big_cnn -------
%fprintf(fid1,'setrl r13,#%d  //SADDR\n',floor(infmap_w*infmap_h/256));
fprintf(fid1,'setrl r13,#%d  //SADDR\n',floor(infmap_w*infmap_h_all/256));
%----------------------------------------------------------------------

fprintf(fid1,'setrh r13,#0   //SADDR\n');

%------- big_cnn -------
%fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(i_addr,2^16));
%fprintf(fid1,'setrh r14,#%d                \n',floor(i_addr/2^16));
fprintf(fid1,'mov r14,r1\n');
%----------------------------------------------------------------------

fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over4,eac[0000],cas[00010101]\n');
fprintf(fid1,'ares mode=master,sel=select3,sel_data_sour1\n');
fprintf(fid1,'//slave config -----------------------------------\n');
fprintf(fid1,'setrl r18,#%d     //W[15: 0]\n',infmap_w);
fprintf(fid1,'setrh r18,#0      //W[31:16]\n');

%------- big_cnn -------
%fprintf(fid1,'setrl r19,#%d     //H[15: 0]\n',infmap_h);

fprintf(fid1,'setrl r19,#%d     //H[15: 0]\n',infmap_h_all);
fprintf(fid1,'cmp r0,#%d\n',loop_num);
fprintf(fid1,'beq __input_h_branch1_end\n');
fprintf(fid1,'setrl r19,#%d     //H[15: 0]\n',infmap_h_1st);
fprintf(fid1,'cmp r7,#%d\n',loop_num);
fprintf(fid1,'beq __input_h_branch1_end\n');
fprintf(fid1,'setrl r19,#%d     //H[15: 0]\n',infmap_h);
fprintf(fid1,'__input_h_branch1_end:\n');
%----------------------------------------------------------------------

fprintf(fid1,'setrh r19,#0      //H[31:16]\n');
fprintf(fid1,'setrl r20,#%d     //C[15: 0]\n',infmap_c);
fprintf(fid1,'setrh r20,#0      //C[31:16]\n');
fprintf(fid1,'setrl r21,#0      //local memory base address\n');
fprintf(fid1,'setrh r21,#0x%x%x00 //\n',0,0);
fprintf(fid1,'dstm0 slave0,mode=rotate,blk=0,precision=0\n');
fprintf(fid1,'dstm0 slave0,inband=64bit,outband=256bit\n');
fprintf(fid1,'//------------------------------------------------\n');
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait slave0\n');

fprintf(fid1,'//================================================\n');
fprintf(fid1,'//Calculation\n');
fprintf(fid1,'//================================================\n');
fprintf(fid1,'//memory ------------------------------------------------\n');
fprintf(fid1,'memc  mode=1,access=1,grp0=1,grp1=1,grp2=1,grp3=1,grp4=1,grp5=1\n');
fprintf(fid1,'//connect -----------------------------------------------\n');
if(bias==0 && shift_per_ch_en==0)
    
    fprintf(fid1,'mnts sel=mas0-1,p0-lmdat0=grp0,p0-lmdat1=grp1,p0-lmdat2=grp2,p0-lmdat3=grp3\n');
else
    fprintf(fid1,'mnts sel=p-rd0,rd=iord0\n');
    fprintf(fid1,'mnts sel=io-rd0,inside=3,outside=prd0\n');
    fprintf(fid1,'mnts sel=mas0-1,p0-iodat=iord0,p0-lmdat0=grp0,p0-lmdat1=grp1,p0-lmdat2=grp2,p0-lmdat3=grp3\n');
end
fprintf(fid1,'mnts sel=mas0-2,p1-lmdat0=grp4,p1-lmdat1=grp5\n');
fprintf(fid1,'mnts sel=grp0,lmrd=m0p0_0\n');
fprintf(fid1,'mnts sel=grp1,lmrd=m0p0_1\n');
fprintf(fid1,'mnts sel=grp2,lmrd=m0p0_2\n');
fprintf(fid1,'mnts sel=grp3,lmrd=m0p0_3\n');
fprintf(fid1,'mnts sel=grp4,lmrd=m0p1_0\n');
fprintf(fid1,'mnts sel=grp5,lmrd=m0p1_1\n');
fprintf(fid1,'mnts sel=pe,row=m0l,col=m0h\n');
fprintf(fid1,'mnts sel=io-wr,din=pe\n');
fprintf(fid1,'mnts sel=p-wr,wr=iowr\n');
fprintf(fid1,'////master ------------------------------------------------\n');

kw_padd_l_ext = 0;
if(ceil((kernel_w+kw_padd_l_ext)/(1*4))==ceil((paddin_wl+kw_padd_l_ext)/(4*1)))
    w_padd_l_ext = ceil(paddin_wl/(4*1))-1;
    w_padd_mask = 0;
else
    w_padd_l_ext =ceil(paddin_wl/(4*1));
    w_padd_mask = mod((paddin_wl+kw_padd_l_ext),4*1)~=0;
end

paddin_wl_nor = paddin_wl+kw_padd_l_ext;
kernel_w_nor  = kernel_w + kw_padd_l_ext;

if(mod(infmap_w*stride_w_d,4*1)==0)
  iw_remainder = 4*1 ;
else
  iw_remainder = mod(infmap_w*stride_w_d,4*1);
end

if(mod(kernel_w_nor,4*1)==0)
  kw_remainder = 4*1;
else
  kw_remainder = mod(kernel_w_nor,4*1);
end

paddin_wr_nor = oufmap_w*1 + kernel_w - 1 - (infmap_w*stride_w_d) - paddin_wl ;

if(iw_remainder + paddin_wr_nor <= kw_remainder)
  w_padd_r_ext = 0;
else
  w_padd_r_ext = ceil((iw_remainder + paddin_wr_nor -kw_remainder)/(4*stride_w));
end
% paddin_hb_real = (oufmap_h-1)*1+kernel_h-paddin_ht-((infmap_h-1)*stride_h_d+1);%paddin_hb

paddin_hb_real      = 0;
paddin_hb_real_last = paddin_hb;








c_map_cnt0 = ceil(infmap_c/8);
xc_map_cnt1 = 0;
kw_map_cnt2 = kernel_w;
xkw_map_cnt3= 3;
kh_map_cnt4 = kernel_h;
xkh_map_cnt5= 1;
w_map_cnt6  =ceil((oufmap_w-1-ceil(paddin_wl/stride_w))/4)+1+w_padd_l_ext;
xw_map_cnt7 = 0;
%h_map_cnt8  = oufmap_h;
xh_map_cnt9 = 16;
g_map_cnt10 = ceil(kernel_n/2)+1;
xg_map_cnt11 = 0;
% gs_map_cnt12 = ceil(kernel_n/8)+1;
% xgs_map_cnt13= 0;



c_stride_inf = 1 ;
c_stride_ker = 1 ;
kw_stride_inf = ceil(infmap_c/8);
kw_stride_ker = ceil(infmap_c/8);
kh_stride_inf = ceil(infmap_c/8)*ceil(infmap_w/4);
kh_stride_ker = ceil(infmap_c/8)*kernel_w;
w_stride_inf = ceil(infmap_c/8);
w_stride_ker = 0;
h_stride_inf = ceil(infmap_c/8)*ceil(infmap_w/4)*stride_h;
h_stride_ker = 0;%ignore
% g_stride_inf = 0;
% g_stride_ker = kernel_w*kernel_h*ceil(infmap_c/8); 
g_stride_inf = 0;
g_stride_ker = kernel_w*kernel_h*ceil(infmap_c/8);

if(w_padd_l_ext==0 && paddin_ht==0)
    inf_base_addr = 0;
else
    inf_base_addr = 2^32 - ceil(w_padd_l_ext/stride_w_d) * ceil(infmap_c/8) * stride_w - ceil(paddin_ht/stride_h_d)*kh_stride_inf;
    
end

if(w_padd_l_ext==0 && paddin_ht_1st==0)
    inf_base_addr_1st = 0;
else
    inf_base_addr_1st = 2^32 - ceil(w_padd_l_ext/stride_w_d) * ceil(infmap_c/8) * stride_w - ceil(paddin_ht_1st/stride_h_d)*kh_stride_inf;
    
end
if(kw_padd_l_ext==0)
    ker_base_addr = 0;
else
    ker_base_addr = 2^32 - kw_padd_l_ext * ceil(infmap_c/8);
end
% shift_per_ch_en = 0;


fprintf(fid1,'setrl r8, #%d   //S+T\n',mod( c_map_cnt0,256)+mod( xc_map_cnt1,256)*256);
fprintf(fid1,'setrh r8, #%d   //R+W\n',mod(kh_map_cnt4,256)+mod(xkh_map_cnt5,256)*256);
fprintf(fid1,'setrl r9, #%d   //S+T\n',floor( c_map_cnt0/256)+0);
fprintf(fid1,'setrh r9, #%d   //R+W\n',floor(kh_map_cnt4/256)+0);
fprintf(fid1,'ares mode=master,sel=select0,chs[0101],sel_row0,cmc[1010],ces[00000000]\n');
fprintf(fid1,'setrl r8, #%d   //S+T\n',mod(kw_map_cnt2,256)+mod(xkw_map_cnt3,256)*256);
fprintf(fid1,'setrh r8, #%d   //R+W\n',mod( w_map_cnt6,256)+mod( xw_map_cnt7,256)*256);
fprintf(fid1,'setrl r9, #%d   //S+T\n',floor(kw_map_cnt2/256)+0);
fprintf(fid1,'setrh r9, #%d   //R+W\n',floor( w_map_cnt6/256)+0);
fprintf(fid1,'ares mode=master,sel=select0,chs[0101],sel_row1,cmc[1010],ces[01010100]\n');

%------- big_cnn -------
%fprintf(fid1,'setrl r8, #%d   //S+T\n',mod( h_map_cnt8 ,256)+mod( xh_map_cnt9 ,256)*256);
%fprintf(fid1,'setrl r9, #%d   //S+T\n',floor( h_map_cnt8 /256)+0);

fprintf(fid1,'setrl r8, #%d   //S+T\n',mod( oufmap_h_all ,256)+mod( xh_map_cnt9 ,256)*256);
fprintf(fid1,'setrl r9, #%d   //S+T\n',floor( oufmap_h_all /256)+0);
fprintf(fid1,'cmp r0,#%d\n',loop_num);%first=last
fprintf(fid1,'beq __output_h_branch0_end\n');
fprintf(fid1,'setrl r8, #%d   //S+T\n',mod( oufmap_h_1st ,256)+mod( xh_map_cnt9 ,256)*256);
fprintf(fid1,'setrl r9, #%d   //S+T\n',floor( oufmap_h_1st /256)+0);
fprintf(fid1,'cmp r7,#%d\n',loop_num);
fprintf(fid1,'beq __output_h_branch0_end\n');
fprintf(fid1,'setrl r8, #%d   //S+T\n',mod( oufmap_h_last ,256)+mod( xh_map_cnt9 ,256)*256);
fprintf(fid1,'setrl r9, #%d   //S+T\n',floor( oufmap_h_last /256)+0);
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'beq __output_h_branch0_end\n');
fprintf(fid1,'setrl r8, #%d   //S+T\n',mod( oufmap_h ,256)+mod( xh_map_cnt9 ,256)*256);
fprintf(fid1,'setrl r9, #%d   //S+T\n',floor( oufmap_h /256)+0);
fprintf(fid1,'__output_h_branch0_end:\n');
%-------------------------------------------------------------------------------------------

fprintf(fid1,'setrh r8, #%d   //R+W\n',mod( g_map_cnt10,256)+mod( xg_map_cnt11,256)*256);
fprintf(fid1,'setrh r9, #%d   //R+W\n',floor( g_map_cnt10/256)+0);
fprintf(fid1,'ares mode=master,sel=select0,chs[0101],sel_row2,cmc[1010],ces[01010100]\n');
% fprintf(fid1,'setrl r8, #%d   //S+T\n',mod( gs_map_cnt12 ,256)+mod( xgs_map_cnt13 ,256)*256);
% fprintf(fid1,'setrh r8, #%d   //R+W\n',mod( 0,256)+mod( 0,256)*256);
% fprintf(fid1,'setrl r9, #%d   //S+T\n',floor( gs_map_cnt12 /256)+0);
% fprintf(fid1,'setrh r9, #%d   //R+W\n',floor( 0/256)+0);
% fprintf(fid1,'ares mode=master,sel=select0,chs[0101],sel_row3,cmc[1010],ces[01010100]\n');
fprintf(fid1,'ares mode=master,sel=select1,sel_hold,or,en_from_sour1,sel_en_line1,elf[0000],efcs[10101010]\n');
fprintf(fid1,'ares mode=master,sel=select1,sel_hold,or,en_from_sour1,sel_en_line3,elf[0000],efcs[10101010]\n');
%%%% infmap P0 address %%%%%
fprintf(fid1,'setrl r10,#%d     \n',mod( c_stride_inf,256));
fprintf(fid1,'setrh r10,#%d     \n',mod(kh_stride_inf,256));
fprintf(fid1,'setrl r11,#%d     \n',mod(kw_stride_inf,256));
fprintf(fid1,'setrh r11,#%d     \n',mod( w_stride_inf,256));
fprintf(fid1,'setrl r12,#%d     \n',floor( c_stride_inf/256));
fprintf(fid1,'setrh r12,#%d     \n',floor(kh_stride_inf/256));
fprintf(fid1,'setrl r13,#%d     \n',floor(kw_stride_inf/256));
fprintf(fid1,'setrh r13,#%d     \n',floor( w_stride_inf/256));


%------- big_cnn -------
fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(inf_base_addr_1st,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(inf_base_addr_1st/2^16));
fprintf(fid1,'cmp r0,#%d\n',loop_num);%first=last
fprintf(fid1,'beq __inf_base_addr_branch0_end\n');
fprintf(fid1,'cmp r7,#%d\n',loop_num);
fprintf(fid1,'beq __inf_base_addr_branch0_end\n');
fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(inf_base_addr,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(inf_base_addr/2^16));
fprintf(fid1,'__inf_base_addr_branch0_end:\n');
%-------------------------------------------------------------------------------------------

fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_low8,sel_master_over10,eac[0000],cas[01010101]\n');
fprintf(fid1,'setrl r10,#%d     \n',mod( h_stride_inf,256));
fprintf(fid1,'setrh r10,#%d     \n',mod( g_stride_inf,256));
fprintf(fid1,'setrl r12,#%d     \n',floor( h_stride_inf/256));
fprintf(fid1,'setrh r12,#%d     \n',floor( g_stride_inf/256));
fprintf(fid1,'ares mode=master,sel=select2,sel_port0,sel_high8,sel_master_over10,eac[0000],cas[00000101]\n');
%%%% infmap P1 address %%%%
fprintf(fid1,'setrl r10,#%d     \n',mod( c_stride_ker,256));
fprintf(fid1,'setrh r10,#%d     \n',mod(kh_stride_ker,256));
fprintf(fid1,'setrl r11,#%d     \n',mod(kw_stride_ker,256));
fprintf(fid1,'setrh r11,#%d     \n',mod( w_stride_ker,256));
fprintf(fid1,'setrl r12,#%d     \n',floor( c_stride_ker/256));
fprintf(fid1,'setrh r12,#%d     \n',floor(kh_stride_ker/256));
fprintf(fid1,'setrl r13,#%d     \n',floor(kw_stride_ker/256));
fprintf(fid1,'setrh r13,#%d     \n',floor( w_stride_ker/256));
fprintf(fid1,'setrl r14,#%d   //P1-BASEADDR\n',mod(ker_base_addr,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(ker_base_addr/2^16));
fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_low8,sel_master_over0,eac[0000],cas[01010101]\n');
fprintf(fid1,'setrl r10,#%d     \n',mod( h_stride_ker,256));
fprintf(fid1,'setrh r10,#%d     \n',mod( g_stride_ker,256));
fprintf(fid1,'setrl r12,#%d     \n',floor( h_stride_ker/256));
fprintf(fid1,'setrh r12,#%d     \n',floor( g_stride_ker/256));
fprintf(fid1,'setrl r17,#%d                \n',4+bias*2^13+shift_per_ch_en*2^15);
fprintf(fid1,'setrh r17,#%d                \n',8*2^6);

%------- big_cnn -------
fprintf(fid1,'setrl r18,#%d                \n',kernel_w_nor+ log2(stride_w_d)*2^4+ log2(stride_h_d)*2^6+  paddin_wl_nor*2^8+ paddin_ht_1st*2^12);
fprintf(fid1,'setrh r18,#%d                \n',(kernel_h-paddin_hb-1)*2^2+ w_padd_l_ext*2^8+ w_padd_r_ext*2^10+ kw_padd_l_ext*2^13+ w_padd_mask*2^15);
fprintf(fid1,'cmp r0,#%d\n',loop_num);%first=last
fprintf(fid1,'beq __output_h_branch1_end\n');
fprintf(fid1,'setrl r18,#%d                \n',kernel_w_nor+ log2(stride_w_d)*2^4+ log2(stride_h_d)*2^6+  paddin_wl_nor*2^8+ paddin_ht_1st*2^12);
fprintf(fid1,'setrh r18,#%d                \n',(kernel_h-1)*2^2+ w_padd_l_ext*2^8+ w_padd_r_ext*2^10+ kw_padd_l_ext*2^13+ w_padd_mask*2^15);
fprintf(fid1,'cmp r7,#%d\n',loop_num);
fprintf(fid1,'beq __output_h_branch1_end\n');
fprintf(fid1,'setrl r18,#%d                \n',kernel_w_nor+ log2(stride_w_d)*2^4+ log2(stride_h_d)*2^6+  paddin_wl_nor*2^8+ paddin_ht*2^12);
fprintf(fid1,'setrh r18,#%d                \n',(kernel_h-paddin_hb-1)*2^2+ w_padd_l_ext*2^8+ w_padd_r_ext*2^10+ kw_padd_l_ext*2^13+ w_padd_mask*2^15);
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'beq __output_h_branch1_end\n');
fprintf(fid1,'setrl r18,#%d                \n',kernel_w_nor+ log2(stride_w_d)*2^4+ log2(stride_h_d)*2^6+  paddin_wl_nor*2^8+ paddin_ht*2^12);
fprintf(fid1,'setrh r18,#%d                \n',(kernel_h-1)*2^2+ w_padd_l_ext*2^8+ w_padd_r_ext*2^10+ kw_padd_l_ext*2^13+ w_padd_mask*2^15);
fprintf(fid1,'__output_h_branch1_end:\n');
%-------------------------------------------------------------------------------------------


fprintf(fid1,'ares mode=master,sel=select2,sel_port1,sel_high8,sel_master_over4,eac[0000],cas[00000101]\n');

fprintf(fid1,'setrl r15,#%d                \n',0*16+2*4+1);
fprintf(fid1,'ares mode=master,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour5,sel_dp0,dcl2\n');
fprintf(fid1,'setrh r16,#0x0%d03            \n',3);% R rshift 32bit
% if(stride_w~=1)
%     fprintf(fid1,'ares mode=master,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour5,sel_dp0,dcl2\n');
% else
    fprintf(fid1,'ares mode=master,sel=select3,rcils[0101],sel_counter_line1,sel_data_sour5,sel_dp0,dcl2\n');
% end
fprintf(fid1,'setrl r16,#0x0000            \n');% R rshift 32bit
%fprintf(fid1,'setrl r15,#%d                \n',0);
%fprintf(fid1,'setrl r16,#0x0004            \n');% S rshift 64bit
fprintf(fid1,'ares mode=master,sel=select3,rcils[0001],sel_counter_line0,sel_data_sour5,sel_dp1,dcl1\n');

fprintf(fid1,'setrl r14,#%d   //P0-BASEADDR\n',mod(bias_addr,2^16));
fprintf(fid1,'setrh r14,#%d                \n',floor(bias_addr/2^16));
fprintf(fid1,'//------------------ pe config -------------------------\n');
fprintf(fid1,'setrh r23, #%d      // SHIFT\n',cnn_shift_total);
fprintf(fid1,'setrl r23, #0x80%d4 // PERCH\n',shift_per_ch_en*2^3);
fprintf(fid1,'setrl r22, #0x%x%x%x%x\n',ow_msk,ow_1st_msk,ow_last_num,ow_first_num);
fprintf(fid1,'setrh r22, #0x%x\n',ow_num);
fprintf(fid1,'setrl r24, #0  // MMAC0\n');
fprintf(fid1,'setrh r24, #0  // MMAC0\n');
fprintf(fid1,'setrl r25, #0          \n');
fprintf(fid1,'setrh r25, #0          \n');
fprintf(fid1,'setrl r26, #0x4053\n');
fprintf(fid1,'setrh r26, #0x08%x2\n',log2(o_precision)-3);
fprintf(fid1,'setrl r27, #%d    // integr length\n',mod(ceil(infmap_c/8)*kernel_h-1,2^16));
fprintf(fid1,'setrh r27, #%d    // integr length\n',floor((ceil(infmap_c/8)*kernel_h-1)/2^16));
fprintf(fid1,'dprc  intgnet=l3,intgnet-mode=1,comshift=0,outlayer=l6,outlayer-mode=%d\n',5-log2(o_precision));
fprintf(fid1,'//---------------- iow config -----------------\n');
%------- big_cnn -------
%fprintf(fid1,'setrl r20,#%d    //address low  16bit\n',mod(o_addr,2^16));
%fprintf(fid1,'setrh r20,#%d    //address high 16bit\n',floor(o_addr/2^16));
%fprintf(fid1,'setrl r18,#%d    //channel length low  16bit\n', mod(oufmap_w*oufmap_h*o_precision/8,2^16));
%fprintf(fid1,'setrh r18,#%d    //channel length high 16bit\n',floor(oufmap_w*oufmap_h*o_precision/8/2^16));
%fprintf(fid1,'setrl r19,#%d    //channel number\n',kernel_n);
%fprintf(fid1,'setrl r21,#%d    //interval low  16bit\n'  ,mod(oufmap_w*oufmap_h*o_precision/8,2^16));
%fprintf(fid1,'setrh r21,#%d    //interval high 16bit\n',floor(oufmap_w*oufmap_h*o_precision/8/2^16));

fprintf(fid1,'mov r20,r4\n');

fprintf(fid1,'setrl r18,#%d    //channel length low  16bit\n', mod(oufmap_w*oufmap_h_all*o_precision/8,2^16));
fprintf(fid1,'setrh r18,#%d    //channel length high 16bit\n',floor(oufmap_w*oufmap_h_all*o_precision/8/2^16));
fprintf(fid1,'cmp r0,#%d\n',loop_num);%first=last
fprintf(fid1,'beq __output_h_branch2_end\n');
fprintf(fid1,'setrl r18,#%d    //channel length low  16bit\n', mod(oufmap_w*oufmap_h_1st*o_precision/8,2^16));
fprintf(fid1,'setrh r18,#%d    //channel length high 16bit\n',floor(oufmap_w*oufmap_h_1st*o_precision/8/2^16));
fprintf(fid1,'cmp r7,#%d\n',loop_num);
fprintf(fid1,'beq __output_h_branch2_end\n');
fprintf(fid1,'setrl r18,#%d    //channel length low  16bit\n', mod(oufmap_w*oufmap_h_last*o_precision/8,2^16));
fprintf(fid1,'setrh r18,#%d    //channel length high 16bit\n',floor(oufmap_w*oufmap_h_last*o_precision/8/2^16));
fprintf(fid1,'cmp r7,#1\n');
fprintf(fid1,'beq __output_h_branch2_end\n');
fprintf(fid1,'setrl r18,#%d    //channel length low  16bit\n', mod(oufmap_w*oufmap_h*o_precision/8,2^16));
fprintf(fid1,'setrh r18,#%d    //channel length high 16bit\n',floor(oufmap_w*oufmap_h*o_precision/8/2^16));
fprintf(fid1,'__output_h_branch2_end:\n');

fprintf(fid1,'setrl r19,#%d    //channel number\n',kernel_n);
fprintf(fid1,'setrl r21,#%d    //interval low  16bit\n'  ,mod(oufmap_w*oufmap_h_all*o_precision/8,2^16));
fprintf(fid1,'setrh r21,#%d    //interval high 16bit\n',floor(oufmap_w*oufmap_h_all*o_precision/8/2^16));
%------------------------------------------------------------------------------------------------
fprintf(fid1,'iow bw=%dbit,ch3=0,ch2=0,ch1=1,ch0=1\n',o_precision*4);
fprintf(fid1,'init start-master0\n');
fprintf(fid1,'wait iow\n');
%------- big_cnn -------
fprintf(fid1,'cmp r7,#%d\n',loop_num);
fprintf(fid1,'bne __output_addr_branch_start\n');
fprintf(fid1,'add r1,r2\n');
fprintf(fid1,'add r4,r5\n');
fprintf(fid1,'b   __output_addr_branch_end\n');
fprintf(fid1,'__output_addr_branch_start:\n');
fprintf(fid1,'add r1,r3\n');
fprintf(fid1,'add r4,r6\n');
fprintf(fid1,'__output_addr_branch_end:\n');

fprintf(fid1,'sub r7,#1\n');
fprintf(fid1,'cmp r7,#0\n');
fprintf(fid1,'bgt __loop_load_feature\n');
%----------------------------------------
fprintf(fid1,'wait interrupt\n');
fclose(fid1);



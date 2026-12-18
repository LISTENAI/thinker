function [ yk,scale ] = fft_r2_new( x0,w,fft_length ,ifft_mode )
%UNTITLED4 Summary of this function goes here
%   Detailed explanation goes here

if(ifft_mode)
    x0 =conj(x0);
else
    x0 = x0;
end

xx0 = x0;
xx1 = x0;

xin_s0_bit = digitrevorder_new(xx0,2);

scale=[];



xin_serch = [real(xx1)+0.5 imag(xx1)+0.5];
xin_serch_log = ceil(max(log2(abs(xin_serch))));
%printf("max=%d\n", max(abs(xin_serch)));

if(xin_serch_log>=29)
    scale = [scale xin_serch_log-29];
else
    scale = [scale 0];
end

 xx1 = floor(xx1/2^scale(end)+0.5+0.5j);

if(ifft_mode)
    xx1 = conj(xx1);
end
 
 
%stage = int(floor(log2(fft_length(xx0))));
switch(fft_length)
    case 8
        stage = 3;
    case 64
        stage = 6;
    case 128
        stage = 7;
    case 256
        stage = 8;
    case 512
        stage = 9;
end

% for ii=1:1:stage
%     for nn=0:1:1:length(xin_s0_bit)/2-1
%         q=nn;res=0;
%          for tt=0:1:stage-1
%              res=mod(q,2)*2^(stage-2-tt)+res;
%              q=floor(q/2);
%          end
% %         [0:1]*2^(ii-1)+bh*2^(ii)+bl+1
%        
% %         bl = mod(nn,2^(ii-1));
% %         bh = floor(nn/2^(ii-1));
%         bl = mod(res,2^(ii-1));
%         bh = floor(res/2^(ii-1));
%          obs = [0:1]*2^(ii-1)+bh*2^(ii)+bl+1;
%         butfly_0 = xin_s0_bit([0:1]*2^(ii-1)+bh*2^(ii)+bl+1);
%         waddr    = [0:1]*bl*2^(10-ii)+1;
% %         butfly_1_0 = floor( real(butfly_0).*real(w(waddr))+0.5+0.5j);
% %         butfly_1_1 = floor( real(butfly_0).*imag(w(waddr))+0.5+0.5j);
% %         butfly_1_2 = floor( imag(butfly_0).*real(w(waddr))+0.5+0.5j);
% %         butfly_1_3 = floor(-imag(butfly_0).*imag(w(waddr))+0.5+0.5j);
%         butfly_1_0 = real(butfly_0).*real(w(waddr));
%         butfly_1_1 = real(butfly_0).*imag(w(waddr));
%         butfly_1_2 = imag(butfly_0).*real(w(waddr));
%         butfly_1_3 =-imag(butfly_0).*imag(w(waddr));
%        butfly_2   = fft(floor(butfly_1_0+butfly_1_3+0.5)+j*floor((butfly_1_1+butfly_1_2)+0.5))
% %         butfly_2   = floor(fft(butfly_1_0+butfly_1_3+j*(butfly_1_1+butfly_1_2))+0.5+0.5j);
%         xin_s0_bit([0:1]*2^(ii-1)+bh*2^(ii)+bl+1) = butfly_2;
%         tmp = bh*2^(ii)+bl+1;
%     end
%     
%     scale = [scale 0];
%     
%     xin_s0_bit = floor(xin_s0_bit/2^scale(end)+0.5+0.5j);
% end
test = zeros(128,3);
% xx1=xx0;
for ii=1:1:stage
    for nn=0:1:length(xin_s0_bit)/2-1
%         [0:1]*2^(ii-1)+bh*2^(ii)+bl+1
       
%         bl = mod(nn,2^(ii-1));
%         bh = floor(nn/2^(ii-1));
        bl = mod(nn,2^(ii-1));
        bh = floor(nn/2^(ii-1));
        butfly_0 = xx1([0:1]*2^(stage-ii)+bl*2^(stage-ii+1)+bh+1);
        if(ii==1)
            bl_rvs=0;
        else
            bl_rvs=bin2dec((flip(num2str(dec2bin(bl,ii-1)))));
        end
        waddr    = [0:1]*bl_rvs*2^(10-ii)+1;
%        printf("%d,%d, %d,%d, %d,%d, %d,%d\n", bl, bh, 
%          0*2^(stage-ii)+bl*2^(stage-ii+1)+bh+1, 1*2^(stage-ii)+bl*2^(stage-ii+1)+bh+1,
%         waddr(1), waddr(2), 0*2^(stage-ii)+bl*2^(stage-ii+1)+bh+1, 1*2^(stage-ii)+bl*2^(stage-ii+1)+bh+1)
%         butfly_1_0 = floor( real(butfly_0).*real(w(waddr))+0.5+0.5j);
%         butfly_1_1 = floor( real(butfly_0).*imag(w(waddr))+0.5+0.5j);
%         butfly_1_2 = floor( imag(butfly_0).*real(w(waddr))+0.5+0.5j);
%         butfly_1_3 = floor(-imag(butfly_0).*imag(w(waddr))+0.5+0.5j);
        butfly_1_0 = real(butfly_0).*real(w(waddr));
        butfly_1_1 = real(butfly_0).*imag(w(waddr));
        butfly_1_2 = imag(butfly_0).*real(w(waddr));
        butfly_1_3 =-imag(butfly_0).*imag(w(waddr));
       butfly_2   = fft(floor(butfly_1_0+butfly_1_3+0.5)+j*floor((butfly_1_1+butfly_1_2)+0.5));
%        if(ii==8)
           test(nn+1,:)=[nn butfly_2(1) butfly_2(2)];
%        end
%         butfly_2   = floor(fft(butfly_1_0+butfly_1_3+j*(butfly_1_1+butfly_1_2))+0.5+0.5j);
        if real(butfly_2(1)) == -379625063 || imag(butfly_2(1)) == -379625063 || real(butfly_2(2)) == -379625063 || imag(butfly_2(2)) == -379625063
            printf("111\n");
        endif
        xx1([0:1]*2^(stage-ii)+bl*2^(stage-ii+1)+bh+1) = butfly_2;
    end
    
    if(ii==stage)
        scale = [scale 0];
    else
        xin_serch = [real(xx1)+0.5 imag(xx1)+0.5 ];
        xin_serch_log = ceil(max(log2(abs(xin_serch))));
        %printf("max=%d\n", max(abs(xin_serch)));
        if(xin_serch_log>=29)
           scale = [scale xin_serch_log-29];
        else
           scale = [scale 0];
        end
    end
    printf("stage:%d\n", ii);
    for nn=1:1:length(xx1)
      printf("%d, %d\n", real(xx1(nn)), imag(xx1(nn)))
    endfor
%     xin_s0_bit = floor(xin_s0_bit/2^scale(end)+0.5+0.5j);
    xx1 = floor(xx1/2^scale(end)+0.5+0.5j);

    
end

yk=digitrevorder_new(xx1,2);
scale;

% figure;plot(abs(fft(x0)-yk));
% figure;plot(abs(fft(x0)));

end
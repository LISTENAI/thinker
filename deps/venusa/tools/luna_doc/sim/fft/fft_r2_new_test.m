
rand('seed',1);
N = 64
%N = 8
xin = 0:N-1;
xin = zeros(1, N);
for n=1:1:N
   %xin(n) = floor((-1)^(randi(2)-1)*(randi(2^31) - 0.5));
   %xin(n) = src(2*n-1) + j*src(2*n);
   %xin(n) = n;
   %[-2^28, 2^28-1)
   xin(n) = floor((-1)^(randi(2)-1)*(randi(2^28) - 0.5));
   %[-2^15, 2^15-1]
   %xin(n) = floor((-1)^(randi(2)-1)*(randi(2^24) - 0.5));
   %xin(n) = floor((-1)^(randi(2)-1)*(randi(2^16) - 0.5)) + j*floor((-1)^(randi(2)-1)*(randi(2^16) - 0.5));
end
w = round(exp([0:1023]./1024*2*pi*-j)*2^30)/2^30;

[yk, scale] = fft_r2_new(xin, w, N, 0);
scale_all = sum(scale)

yk1 = yk*2^scale_all;
yk2 = fft(xin, N);
mae = mean(abs(yk1 - yk2))

figure;
plot(abs(yk1 - yk2));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

##[yk, scale] = fft_r2_new(xin, w, N, 1);
##scale_all = sum(scale)
##
##yk1 = conj(yk)*(2^scale_all)/N;
##yk2 = ifft(xin, N);
##yk3 = conj(fft(conj(xin)))/N;
##mae = mean(abs(yk1 - yk2))
##
##figure;
##plot(abs(yk1 - yk2));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fin = fopen("./demo.h", "w");

fprintf(fin, "static const complex twiddle[] = {\n");
for n=1:1:length(w)
    fprintf(fin, "{%8d,\t%8d},\t", real(w(n))*(2^30), imag(w(n))*(2^30));
    if mod(n, 16) == 0
        fprintf(fin, "\n");
    endif
end 
fprintf(fin, "};\n");

fprintf(fin, "static const complex xin[] = {\n");
for n=1:1:length(xin)
    fprintf(fin, "{%8d,\t%8d},\t", real(xin(n)), imag(xin(n)));
    if mod(n, 16) == 0
        fprintf(fin, "\n");
    endif
end 
fprintf(fin, "};\n");

fprintf(fin, "static const complex yk[] = {\n");
for n=1:1:length(yk)
    fprintf(fin, "{%8d,\t%8d},\t", real(yk(n)), imag(yk(n)));
    if mod(n, 16) == 0
        fprintf(fin, "\n");
    endif
end 
fprintf(fin, "};\n");

fclose(fin);
clear;
clc;

x = -16:0.001:15;
y = zeros(size(x));
for i = 1:size(y,2)
  y(i) = gelu(x(i));
endfor

%figure;
%plot(x, y);

y1 = zeros(size(x));
for i = 1:size(y1,2)
  x0 = x(i);
  x0 = floor(x0 * 2^27 + 0.5);
  y0 = gelu_q(x0);
  y0 = y0 /(2^27); 
  y1(i) = y0;
endfor

%figure;
%plot(x, y1);

mae = mean(abs(y1 - y));
m = max(abs(y1 - y));

tolerance_mae = 2.32e-4; 
tolerance_max = 1.24e-3;

assert(mae < tolerance_mae, 'Mean Absolute Error exceeds tolerance!');
assert(m < tolerance_max, 'Max Absolute Error exceeds tolerance!');
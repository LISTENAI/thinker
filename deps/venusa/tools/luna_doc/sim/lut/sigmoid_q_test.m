clear;
clc;

x = -16:0.001:15;
y = sigmoid(x);
%figure;
%plot(x, y);

y1 = zeros(size(x));
for i = 1:size(y1,2)
  x0 = x(i);
  x0 = floor(x0 * 2^27 + 0.5);
  y0 = sigmoid_q(x0);
  y0 = y0 /(2^31); 
  y1(i) = y0;
endfor

%figure;
%plot(x, y1);


mae = mean(abs(y1 - y));
m = max(abs(y1 - y));

assert(mae < 2.57e-4, 'Mean Absolute Error exceeds tolerance!');
assert(m < 5.65e-4, 'Max Absolute Error exceeds tolerance!');
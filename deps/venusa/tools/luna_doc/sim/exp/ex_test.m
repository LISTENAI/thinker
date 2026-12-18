x = [-0.99, -0.5, -0.001, 0];
x_int = floor(x*2^25 + 0.5);
y_int = ex(x_int);
y = y_int / 2^23;
y0 = exp(x);
y - y0

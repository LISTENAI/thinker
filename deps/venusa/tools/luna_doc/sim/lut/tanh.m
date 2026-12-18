function y = tanh(x)

y = ((e.^(x) - e.^(-x))) ./ (e.^(x) + e.^(-x));
function y = swish(x)
% swish_ref(x)
% x*sigmoid(x)
y = x .* (1.0 ./ (1 + e.^(-x))); 

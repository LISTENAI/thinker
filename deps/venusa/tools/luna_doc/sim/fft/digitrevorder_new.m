function[y] = digitrevorder_new(x,r)
  n = length(x);
  S = log2(n);
  y = zeros(1, n);
  for input_index = 0:n-1
    output_index = 0;
    temp = input_index;
    for shf = 0:S-1
      output_index = output_index*r + mod(temp,2);
      temp = floor(temp/2);
    end
    y(output_index+1)=x(input_index+1);
  end 
end
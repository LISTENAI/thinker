%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function[oufmap_1d] = ex(data_in)

tayler_coeff = [57364 ,446161 ,2008107 , 5813551, 8388575];
i_num = size(data_in, 2);
oufmap_1d = [];
for i=1:i_num
	x = floor(data_in(i)*774541002/2^31 + 0.5);
  	e = floor(x/2^23);
	e = e+1;
	x = mod(x,2^23);
	x = x - 8388608;%0x800000;

	if 0
	    y=tayler_coeff(1);
	    for j=1:4
	      y=floor(y*x/2^23+0.5) + tayler_coeff(1+j);
	    end
	    y=floor(y*(2^e));
    else
	    y=tayler_coeff(1);
	    for j=1:3
	      y=floor((y*x*2^7+tayler_coeff(1+j)*2^30)/2^30+0.5);
	    end
	    y=floor((y*x*2^7+tayler_coeff(5)*2^30)/2^(30-e)+0.5);
    end

	oufmap_1d = [oufmap_1d y];
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

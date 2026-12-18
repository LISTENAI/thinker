function q = div_newton(a,b,iter,lut_frac_len,pre_frac_len,frac_len,recp_flag)

% to calculate b/a using newton method, i.e., b*1/a
% a : divisor
% b : dividend
% iter : newton iteration number
% pre_frac_len : prepare 1/a beforehand with pre_frac_len precision 
% frac_len : output fractional precision


% note : convert a to be positive before using this function


% check a's msb
msb_loc_a = ceil(log2(abs(a)));

% left shift a to make bit 31 always 1
a_scale_factor = 31-msb_loc_a;
%a_scale = bitshift(a,a_scale_factor);
a_scale = a.*2.^a_scale_factor;

% a float
a_fl = a_scale./2^31;

% init 1/a 
a_rcp = 1./(floor(a_fl.*2^lut_frac_len)./2^lut_frac_len);
a_rcp = floor(a_rcp.*2^pre_frac_len+0.5)./2^pre_frac_len;

for i = 1 : iter
%S(32,31)*S(32,29)=S(64,60)
%S(64,60)-S(64,60)=S(64,60)-->S(32,30)
%S(32,29)*S(32,30)=S(64,59)-->S(32,29)
    a_rcp = a_rcp.*floor((2-a_fl.*a_rcp).*2^30+0.5)./2^30; 
    a_rcp = floor(a_rcp.*2^29+0.5)/2^29;
end

if recp_flag == 0 
    q = a_rcp.*b.*2.^(a_scale_factor-31);
    q = floor(q.*2.^frac_len+0.5)./2.^frac_len;
else
    q = a_rcp;
end

q = reshape(q,[],1);


end
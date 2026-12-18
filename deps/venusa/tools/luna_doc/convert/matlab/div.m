function q = div_newton(a,b,iter,lut_frac_len,pre_frac_len,frac_len,recp_flag,length)

% to calculate b/a using newton method, i.e., b*1/a
% a : divisor
% b : dividend
% iter : newton iteration number
% pre_frac_len : prepare 1/a beforehand with pre_frac_len precision 
% frac_len : output fractional precision


% note : convert a to be positive before using this function


if 0
    % check a's msb
    msb_loc_a = ceil(log2(abs(a)));
    
    % left shift a to make bit 31 always 1
    a_scale_factor = 31-msb_loc_a;
    %a_scale = bitshift(a,a_scale_factor,'int32');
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
        %q = a_rcp.*b.*2.^(a_scale_factor-31);
        %q = floor(q.*2.^frac_len+0.5)./2.^frac_len;
        q = a_rcp.*2.^(a_scale_factor-31);
        q = floor(q.*b.*2.^frac_len+0.5)./2.^frac_len;
    else
        q = a_rcp;
    end

else

    msb_loc_a      = zeros(length,1);
    a_scale_factor = zeros(length,1);
    q              = zeros(length,1);
    % check a's msb
    for k=1:length
    % left shift a to make bit 31 always 1
        if(a(k)<0)
            msb_loc_a(k) = ceil(log2(abs(a(k))));
            a_scale_factor(k) = 31-msb_loc_a(k);
        else
            msb_loc_a(k) = floor(log2(abs(a(k))));
            a_scale_factor(k) = 30-msb_loc_a(k);
        end
    end
    %a_scale = bitshift(a,a_scale_factor,'int32');
    a_scale = a.*2.^a_scale_factor;
    
    % a float
    a_fl = a_scale./2^31;
    
    % init 1/a 
    a_rcp = 1./(floor(a_fl.*2^lut_frac_len)./2^lut_frac_len);

    if 0
        a_rcp = floor(a_rcp.*2^pre_frac_len+0.5)./2^pre_frac_len;
        
        for i = 1 : iter
        %S(32,31)*S(32,29)=S(64,60)
        %S(64,60)-S(64,60)=S(64,60)-->S(32,30)
        %S(32,29)*S(32,30)=S(64,59)-->S(32,29)
            %a_rcp = a_rcp.*floor((2-a_fl.*a_rcp).*2^30+0.5)./2^30; 
            a_delt= 2-a_fl.*a_rcp;
            a_delt= floor((a_delt).*2^30+0.5)./2^30; 
            a_rcp = a_rcp.*a_delt; 
            a_rcp = floor(a_rcp.*2^29+0.5)/2^29;
        end
        
        if recp_flag == 0 
            %q = a_rcp.*b.*2.^(a_scale_factor-31);
            %q = floor(q.*2.^frac_len+0.5)./2.^frac_len;
            %q = a_rcp.*2.^(a_scale_factor-31);
            %q = floor(q.*b.*2.^frac_len+0.5)./2.^frac_len;
            iq = int64(a_rcp.*2^29).*int64(b);
            sq = bitshift(iq,1-(29+(31-a_scale_factor)-frac_len),'int64');
            q  = floor(double(sq)/2+0.5);
        else
            q = a_rcp.*2^29;
        end
    else
        a_rcp = floor(a_rcp.*2^pre_frac_len+0.5);
        for i = 1 : iter
        %S(32,31)*S(32,29)=S(64,60)
        %S(64,60)-S(64,60)=S(64,60)-->S(32,30)
        %S(32,29)*S(32,30)=S(64,59)-->S(32,29)
            %a_rcp = a_rcp.*floor((2-a_fl.*a_rcp).*2^30+0.5)./2^30; 
            a_delt   = int64(2*2^60)-int64(a_scale).*int64(a_rcp);
            a_delt_s = bitshift(a_delt,-29);
            a_delt_d = floor(double(a_delt_s)/2+0.5);
            a_rcp_i  = int64(a_rcp).*int64(a_delt_d); 
            a_rcp_s  = bitshift(a_rcp_i,-29);
            a_rcp    = floor(double(a_rcp_s)/2+0.5);
        end
        iq = int64(a_rcp).*int64(b);
        sq = bitshift(iq,1-(29+(31-a_scale_factor)-frac_len));
        q  = floor(double(sq)/2+0.5);
    end

end

q = reshape(q,[],1);


end

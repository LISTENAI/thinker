#!/bin/sh
# $1: input file

chip_info_venus=$(head -c 213  $1 | tail -c 5)
chip_info_vega=$(head -c 212  $1 | tail -c 4)
chip_info_vegah=$(head -c 229  $1 | tail -c 5)
chip_info_arcs=$(head -c 340  $1 | tail -c 4)
chip_info_mars=$(head -c 180  $1 | tail -c 4)
chip_info_apus=$(head -c 180  $1 | tail -c 4)

if [ "$chip_info_venus" == "VENUS" ]
then
    echo "make header for venus"
	img_hdr_pos=192
	img_size_pos=196   # 192 + 4
	hdr_sum_pos=252    # 192 + 60
elif [ "$chip_info_vega" == "VEGA" ]
then
    echo "make header for vega"
	img_hdr_pos=192
	img_size_pos=196   # 192 + 4
	hdr_sum_pos=252    # 192 + 60	
elif [ "$chip_info_vegah" == "VEGAH" ]
then
    echo "make header for vegah"
	img_hdr_pos=208
	img_size_pos=212   # 208 + 4
	hdr_sum_pos=252    # 208 + 44	
elif [ "$chip_info_arcs" == "ARCS" ]
then
    echo "make header for arcs"
    img_hdr_pos=320
    img_size_pos=324   # 320 + 4
    hdr_sum_pos=380    # 320 + 60	
elif [ "$chip_info_mars" == "MARS" ]
then
    echo "make header for mars"
    img_hdr_pos=160
    img_size_pos=164   # 160 + 4
    hdr_sum_pos=220    # 160 + 60	
elif [ "$chip_info_mars" == "APUS" ]
then
    echo "make header for apus"
    img_hdr_pos=160
    img_size_pos=164   # 160 + 4
    hdr_sum_pos=220    # 160 + 60	
else
    echo "error: unsupported binary files"
	exit
fi


# output image size
img_size=$(stat -c "%s" $1)
printf \""%x:%02x%02x%02x%02x"\" $img_size_pos $((img_size&0xff)) \
 $((img_size>>8 &0xff)) $((img_size>>16 &0xff)) $((img_size>>24)) \
 | xxd -r - $1
 
# output header check sum and vector check sum
sumv=0
sumh=0
i=0
for val in $(od -An -v -j 0 -N $hdr_sum_pos -t u1 $1)
do
	if ((i < $img_hdr_pos))
	then
		((sumv+=val))
	else
		((sumh+=val))
	fi
	((i++))
done
((sumv+=sumh + (sumh&0xff) + (sumh>>8)))

printf \""%x:%02x%02x%02x%02x"\" $hdr_sum_pos $((sumh&0xff)) \
 $((sumh>>8)) $((sumv&0xff)) $((sumv>>8)) | xxd -r - $1

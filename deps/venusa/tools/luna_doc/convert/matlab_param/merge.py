#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

def merge_files(
    input_files: list,
    output_file: str = "merged_output.txt",
    replace_str:  str = "",
    quiet: bool = False
) -> None:
    """
    合并多个文件到一个文件中
    
    参数:
        input_files: 要合并的文件路径列表
        output_file: 输出文件路径
        replace_str: 替换的文本字符串(old1:new1,old1:new1)
        quiet: 是否静默模式(不显示进度)
    """
    total_lines = 0
    output_path = Path(output_file)
    replace_array = replace_str.split(',') if replace_str else []
    replace_array = [replace_str.split(':') for replace_str in replace_array]
    #print(replace_str)
    #print(replace_array)
    try:
        with output_path.open('w', encoding='utf-8') as out_f:
            out_f.write("#include <stdint.h>\n")
            out_f.write("#include \"../luna_privates.h\"\n")
            for file_path in input_files:
                input_path = Path(file_path)
                if not input_path.exists():
                    print(f"错误: 文件 {file_path} 不存在", file=sys.stderr)
                    sys.exit(1)
                
                if not quiet:
                    print(f"处理中: {input_path.name}", file=sys.stderr)
                
                
                with input_path.open('r', encoding='utf-8') as in_f:
                    # 写入文件内容
                    for line in in_f:
                        line = line.replace("#include \"test.h\"", "")
                        line = line.replace("const uint32_t", "__luna_cmd_attr__ uint32_t")
                        for old, new in replace_array:
                            line = line.replace(old, new)
                        out_f.write(line)
                        total_lines += 1
        
        if not quiet:
            print(f"\n合并完成! 共处理 {len(input_files)} 个文件", file=sys.stderr)
            print(f"输出到: {output_path.resolve()}", file=sys.stderr)
            print(f"总行数: {total_lines}", file=sys.stderr)
    
    except PermissionError:
        print(f"错误: 没有写入权限 {output_file}", file=sys.stderr)
        sys.exit(1)
    except UnicodeDecodeError:
        print("错误: 文件编码问题，请尝试指定编码", file=sys.stderr)
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="合并多个文件到一个文件",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        'files',
        nargs='+',
        help='要合并的文件列表(支持通配符)'
    )
    parser.add_argument(
        '-o', '--output',
        default='merged_output.txt',
        help='输出文件名(默认: merged_output.txt)'
    )
    parser.add_argument(
        '-q', '--quiet',
        action='store_true',
        help='静默模式(不显示进度)'
    )
    parser.add_argument(
        '-r', '--replace',
        default='',
        help='替换字符串列表(默认: )'
    )
    args = parser.parse_args()
    
    merge_files(
        input_files=args.files,
        output_file=args.output,
        replace_str=args.replace,
        quiet=args.quiet
    )

if __name__ == '__main__':
    main()
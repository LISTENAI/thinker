import argparse
import os
import yaml

parser = argparse.ArgumentParser(
    description='A tool for building the DSP firmware of the scanning pen, developed by the LISTENAI firmware R&D team.')
parser.add_argument('--board', '-b', help='define the board name', default='')
parser.add_argument('--overlay', '-o', nargs='+',
                    type=str, help='overlay list', default='')
parser.add_argument('--toolchain', '-t',
                    help='toolchain file path', default='')
parser.add_argument('--build', '-B',
                    help='path to build', default='build')

parser.add_argument('--release', '-r',
                    help='mark as a release version', action='store_true')

parser.add_argument('--multiple', '-m',
                    help='multiple application build', action='store_true')

parser.add_argument('--multiple_conf', '-M',
                    help='multiple application build file', default='multiple.yml')

parser.add_argument('--pristine', '-p',
                    help='pristine always', action='store_true')

parser.add_argument('--bin_packet', '-P',
                    help='bin packet output', action='store_true')

args = parser.parse_args()


def build(board: str, overlay: str, toolchain: str, build_path: str, release: bool):
    _release = "-DCMAKE_BUILD_TYPE=Release" if release else "-DCMAKE_BUILD_TYPE=Debug"
    if len(toolchain) == 0:
        cmd = str.format(
            r"cmake -G Ninja -DBOARD='{}' -DOVERLAY_CONFIG='{}' {} -B {}", board, overlay, _release, build_path)
    else:
        cmd = str.format(
            r"cmake -G Ninja -DBOARD='{}' -DOVERLAY_CONFIG='{}' {} -B {} -DCMAKE_TOOLCHAIN_FILE={}", board, overlay, _release, build_path, toolchain)
        
    ret = os.system(cmd)
    if ret != 0:
        return ret
    cmd = str.format(r'cmake --build {} -j', build_path)
    ret = os.system(cmd)
   
    return ret



def build_all(release_conf: str, bin_packet: bool):
    with open(release_conf, 'r') as f:
        data = yaml.load(f, Loader=yaml.FullLoader)

    ret = 0
    board_list = data['multiple']
    for board in board_list:
        board_properties = board['board']
        build_path = os.path.join(
            args.build, board_properties['name'], board_properties['application'])
        overlay = '' if board_properties['overlay'] is None else board_properties['overlay']
        ret = build(board_properties['name'], overlay,
              args.toolchain, build_path, args.release)
        
        if ret != 0:
            return ret

        if bin_packet is True:
            bin_path = os.path.join(
                args.build, 'bins', board_properties['name'], board_properties['application'])
            if os.path.exists(bin_path) is False:
                os.makedirs(bin_path)
            cmd = str.format(r'cp {} {}', os.path.join(
                build_path, 'venus_cp.bin'), os.path.join(bin_path, 'venus_cp.bin'))
            ret = os.system(cmd)
            if ret != 0:
                return ret
    return ret


if __name__ == '__main__':
    if args.pristine is True:
        os.system(str.format(r'rm -rf {}', args.build))
    
    ret = -1
    if args.multiple is True:
        ret = build_all(args.multiple_conf, args.bin_packet)
    else:
        ret = build(args.board, ' '.join(args.overlay),
              args.toolchain, args.build, args.release)
    if ret != 0:
        exit('build failed')

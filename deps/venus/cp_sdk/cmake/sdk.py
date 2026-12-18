#!/usr/bin/env python

import os
import subprocess
import shutil
from argparse import ArgumentParser

sdk_path = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))

def build(toolchain, project_dir, clean):
    build_dir = os.path.join(os.getcwd(), 'build')

    args = ['cmake', '-B', build_dir, '-G', 'Ninja']
    args += ['-DTOOLCHAIN_VARIANT={}'.format(toolchain)] if toolchain else []
    args += ['-DSDK_PATH={}'.format(sdk_path)]
    subprocess.run(args, cwd=project_dir)

    args = ['cmake', '--build', build_dir]
    args += ['--clean-first'] if clean else []
    subprocess.run(args, cwd=project_dir)

def clean():
    build_dir = os.path.join(os.getcwd(), 'build')
    shutil.rmtree(build_dir)

if __name__ == '__main__':
    parser = ArgumentParser()
    subparsers = parser.add_subparsers(dest='action')

    build_parser = subparsers.add_parser('build', help='build project')
    build_parser.add_argument('-t', '--toolchain', help='toolchain variant')
    build_parser.add_argument('-p', '--project-dir', help='project directory (defaults: .)',
        required=False, default='.')
    build_parser.add_argument('-c', '--clean', action='store_true', help='clean before build')

    subparsers.add_parser('clean', help='clean project')

    kwargs = vars(parser.parse_args())
    action = kwargs.pop('action')
    if action in globals():
        globals()[action](**kwargs)
    else:
        parser.print_help()

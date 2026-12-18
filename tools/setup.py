import os
from setuptools import setup,find_packages

this_package_name="pythinker"
    
setup(
	name=this_package_name,
	version="3.1.1",
	description="A DeepLearning inference framework for venus",
	author="listenai",
	author_email="lingerthinker@listenai.com",
	url="https://github.com/LISTENAI/thinker",
	packages=find_packages(),
    package_data={
		# tpacker/resource_packer/_type/_ctype.py reads these at import time.
        "tpacker": ["executor/*.h"],
    },
	include_package_data=True,
    install_requires=[
    'cffi',
    'onnx==1.16.2',
    'numpy',
    'pyserial',
    'sympy',
    'matplotlib',
    ],
    entry_points={
          "console_scripts": [
            "tpacker=tpacker.tpacker:main",
            "tvalidator=tvalidator.validator:main",
            "tprofile=tprofile.src.tprofile_cli:main",
            "tchipchecker=tchipcheck.checker:main",
            ],
    },

    classifiers=[
        "Operating System :: OS Independent",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python",
    ],

)

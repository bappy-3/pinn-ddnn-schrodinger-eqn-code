from setuptools import setup, find_packages

setup(
    name='pinn-ddnn-schrodinger',
    version='1.0.0',
    description='Systematic Comparison of PINNs and DDNNs for 1D Schrodinger Equation',
    author='Research Team',
    author_email='research@institution.edu',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    python_requires='>=3.9',
    install_requires=[
        'torch>=2.0.0',
        'numpy>=1.24.0',
        'scipy>=1.10.0',
        'pandas>=2.0.0',
        'matplotlib>=3.7.0',
        'seaborn>=0.12.0',
        'tensorboard>=2.13.0',
        'tqdm>=4.65.0',
        'pyyaml>=6.0',
    ],
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Physics',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
)

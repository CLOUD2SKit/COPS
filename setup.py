from setuptools import setup, find_packages

extras = {
    'dev': [
        'pytest>=7.0',
        'pytest-cov',
        'flake8',
        'black',
        'isort',
        'sphinx',
        'sphinx_rtd_theme',
        'myst-nb',
    ],
    'gui': [
        'PyQt6>=6.4.0',
    ],
    # Optional ML sizing/classification; RF/HGB bundle artefacts need exactly 1.8.0.
    'ml': [
        'scikit-learn==1.8.0',
        'joblib>=1.3',
        'threadpoolctl>=3.2',
    ],
}
extras['all'] = extras['dev'] + extras['gui'] + extras['ml']

setup(
    name='cops',
    packages=find_packages(),
    install_requires=[
        'xarray>=2023.1.0',
        'pandas>=2.0.0',
        'numpy>=1.24.0',
        'scipy>=1.10.0',
        'matplotlib>=3.7.0',
        'netCDF4>=1.6.0',
        'opencv-python>=4.8.0',
        'tqdm>=4.65.0',
        'scikit-image>=0.19.0',
        'nrc_spifpy @ git+https://github.com/huangynj/COPS-NRC-SPIFpy.git@7ceca7d02916a805c08354f35c9a26d2991ef3ee',
        # Add other dependencies as needed
    ],
    author='Yongjie Huang',
    author_email='huangynj@gmail.com',
    description='Cloud Optical-array probe Processing Software (COPS)',
    url='https://github.com/CLOUD2SKit/COPS.git',
    extras_require=extras,
    # Add more Metadata as needed
    entry_points={
        'console_scripts': [
            'cops-browser=cops.gui.main:main',
        ],
    },
)

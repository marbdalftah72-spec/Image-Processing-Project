from setuptools import setup, find_packages

setup(
    name="image-processing-project",
    version="0.1.0",
    description="Advanced Image Processing Research Project — ELE 261 | NINU",
    author="Ammar Abdelfattah Jouda Saleh",
    author_email="marbdalftah72@gmail.com",
    url="https://github.com/marbdalftah72-spec/Image-Processing-Project",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "opencv-python>=4.8.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "scikit-image>=0.21.0",
        "matplotlib>=3.7.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
    ],
)

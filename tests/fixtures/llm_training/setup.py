from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension as DeviceExtension

setup(
    name="training_kernels",
    ext_modules=[DeviceExtension("training_kernels", ["kernels/scale.cu"])],
    cmdclass={"build_ext": BuildExtension},
)

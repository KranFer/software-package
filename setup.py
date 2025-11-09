from setuptools import setup, Extension, find_packages
from Cython.Build import cythonize
import numpy

# --- Собираем Cython-расширения ---
extensions = [
    Extension("access.pep", ["access/pep.pyx"], include_dirs=[numpy.get_include()]),
    Extension("access.ra_manager", ["access/ra_manager.pyx"], include_dirs=[numpy.get_include()]),
    Extension("task.regional_task_manager", ["task/regional_task_manager.pyx"], include_dirs=[numpy.get_include()]),
    Extension("comm.secure_comm", ["comm/secure_comm.pyx"], include_dirs=[numpy.get_include()]),
    Extension("trust.trust_engine", ["trust/trust_engine.pyx"], include_dirs=[numpy.get_include()]),
    Extension("sim.simulation_controller", ["sim/simulation_controller.pyx"], include_dirs=[numpy.get_include()]),
    Extension("core.agent_core", ["core/agent_core.pyx"], include_dirs=[numpy.get_include()]),
    Extension("core.behavior_module", ["core/behavior_module.pyx"], include_dirs=[numpy.get_include()]),
    Extension("core.physics_module", ["core/physics_module.pyx"], include_dirs=[numpy.get_include()]),
]

# --- Setup ---
setup(
    name="cyber_physical_swarm",
    version="0.1",
    packages=find_packages(),
    ext_modules=cythonize(
        extensions,
        compiler_directives={"language_level": "3", "boundscheck": False, "cdivision": True}
    ),
    install_requires=[
        "numpy",
        "pynacl",
        "h5py",
        "pyyaml",
    ],
    zip_safe=False,
)

import os
from setuptools import setup, find_namespace_packages


# Load package info, without importing the package
basedir = os.path.dirname(os.path.abspath(__file__))
package_info_path = os.path.join(basedir, "dwave", "inspector", "package_info.py")
package_info = {}
with open(package_info_path, encoding='utf-8') as f:
    exec(f.read(), package_info)


# Package requirements, minimal pinning
install_requires = [
    'dimod>=0.12.0',
    'dwave-system>=1.18.0',
    'dwave-cloud-client>=0.13.0,<0.15.0',
    'Flask>=2.2,<4',
    'numpy',
    'meteorjson>=3.13,<4',  # security-patched orjson drop-in (supported until May 2027)
    # dwave-inspectorapp==0.3.3
]

# Package extras requirements
extras_require = {
    'test': ['coverage>=7.0.0', 'vcrpy'],
}

classifiers = [
    'License :: OSI Approved :: Apache Software License',
    'Operating System :: OS Independent',
    'Development Status :: 3 - Alpha',
    'Programming Language :: Python :: 3',
    'Programming Language :: Python :: 3.11',
    'Programming Language :: Python :: 3.12',
    'Programming Language :: Python :: 3.13',
    'Programming Language :: Python :: 3.14',
    'Programming Language :: Python :: 3.15',
]

packages = find_namespace_packages(include=['dwave.*'])

python_requires = '>=3.11'

setup(
    name=package_info['__package_name__'],
    version=package_info['__version__'],
    author=package_info['__author__'],
    author_email=package_info['__author_email__'],
    description=package_info['__description__'],
    long_description=open('README.rst', encoding='utf-8').read(),
    url=package_info['__url__'],
    license=package_info['__license__'],
    packages=packages,
    entry_points={
        package_info['entry_point_group']['viewers']: [
            'jupyter_inline = dwave.inspector.viewers:jupyter_inline',
            'browser_tab = dwave.inspector.viewers:webbrowser_tab',
            'browser_window = dwave.inspector.viewers:webbrowser_window',
        ],
        package_info['entry_point_group']['proxies']: [
            'jupyter_server_proxy = dwave.inspector.proxies:jupyter_server_proxy',
        ],
        package_info['entry_point_group']['contrib']: [
            'dwave-inspector = dwave.inspector.package_info:contrib'
        ]
    },
    python_requires=python_requires,
    install_requires=install_requires,
    extras_require=extras_require,
    classifiers=classifiers,
    zip_safe=False,
)

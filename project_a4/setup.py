from setuptools import setup
import os
from glob import glob

package_name = 'project_a4'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*.py'))),
        (f'share/{package_name}/config', ['config/params.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='macos',
    maintainer_email='khaidoanhtkg@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'drive_control = project_a4.drive_control:main',
            'safety_node = project_a4.safety_node:main',
            'gap_follow = project_a4.gap_follow:main',
        ],
    },
)

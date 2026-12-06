import os
from glob import glob

from setuptools import setup

package_name = 'go2_scale'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'weights'),
            glob(os.path.join(package_name, '*.pt'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='unitree',
    maintainer_email='unitree@todo.todo',
    description='Go2 visual detection node: YOLOv8 inference on RealSense RGB-D, '
                'publishes detection results on /photo_data.',
    license='GPL-3.0-or-later',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'go2_yolov8 = go2_scale.go2_yolov8:main'
        ],
    },
)

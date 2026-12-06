from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'koda_wakeword'

data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    (os.path.join('share', package_name, 'models'), glob('models/*.onnx') + glob('models/*.tflite')),
    (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
]

# Recursively include bundled Vosk offline English model files
vosk_dir = os.path.join('models', 'vosk-model-small-en-us-0.15')
if os.path.isdir(vosk_dir):
    for root, _, files in os.walk(vosk_dir):
        if files:
            dest = os.path.join('share', package_name, root)
            src_files = [os.path.join(root, f) for f in files]
            data_files.append((dest, src_files))

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools', 'numpy', 'scipy', 'openwakeword', 'onnxruntime', 'vosk'],
    zip_safe=True,
    maintainer='Teleoperated and proud',
    maintainer_email='noreply@github.com',
    description='Offline voice HRI stack for Coda: openWakeWord ("Coda"), Vosk English ASR, and Kokoro-82M TTS',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'wakeword_node = koda_wakeword.wakeword_node:main',
            'test_wakeword = koda_wakeword.test_wakeword:main',
            'tts_node = koda_wakeword.tts_node:main',
            'mock_robot_node = koda_wakeword.mock_robot_node:main',
        ],
    },
)

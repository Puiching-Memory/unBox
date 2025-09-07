# unBox

## conda

conda create -n unBox python=3.13
conda activate unBox

## install dependencies
pip install -r requirements.txt


## 打包
python -m nuitka --mode=onefile --report=compilation-report.xml main.py
python -m nuitka --mode=onefile --report=compilation-report.xml shaders\2dSDF.py

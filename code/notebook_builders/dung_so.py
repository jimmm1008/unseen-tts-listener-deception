"""Dung trich_diem_kaggle.ipynb tu trich_diem.py (chay lai moi khi sua ma)."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); ma = open(os.path.join(D, '..', 'trich_diem.py'), encoding='utf-8').read()
O = ["""# So RIENG TU. Khong cong khai so nay va Output cua no (co diem theo tung doan). Bat Internet; may T4 hoac CPU deu chay.
import os, glob
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN']=UserSecretsClient().get_secret('HF_TOKEN')
os.makedirs('/kaggle/temp/vo',exist_ok=True)
VAO=' '.join(d for d,_,_ in os.walk('/kaggle/input')) if os.path.isdir('/kaggle/input') else ''   # gan Output phien truoc (va tieng.npz cua V2 neu co) de lam tiep
%cd /kaggle/temp/vo
""", '%%writefile trich_diem.py\n' + ma, """# onnxruntime can cho may do. Chi doi thanh True khi nguoi dung cho cai thu vien.
CHO_CAI_ONNXRUNTIME=False
import importlib.util, torch
co=importlib.util.find_spec('onnxruntime') is not None; print('onnxruntime:', co, '| GPU:', torch.cuda.is_available())
if not co and CHO_CAI_ONNXRUNTIME:
    goi='onnxruntime-gpu' if torch.cuda.is_available() else 'onnxruntime'
    !env -u HF_TOKEN pip install -q {goi}
""", "!python -u trich_diem.py --viec loi --ra /kaggle/working/vo --vao $VAO 2>&1 | tee -a /kaggle/working/trich_loi.log",
     "!python -u trich_diem.py --viec tieng --ra /kaggle/working/vo --vao $VAO 2>&1 | tee -a /kaggle/working/trich_tieng.log"]
o = [dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O]
md = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}, 'kaggle': {'accelerator': 'nvidiaTeslaT4', 'dataSources': [], 'isGpuEnabled': True, 'isInternetEnabled': True, 'language': 'python', 'sourceType': 'notebook'}}
json.dump(dict(cells=o, metadata=md, nbformat=4, nbformat_minor=4), open(os.path.join(D, 'trich_diem_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print('xong', len(ma))

"""Offline course reproduction. No network requests or API keys."""
from pathlib import Path
import subprocess,sys,os
root=Path(__file__).resolve().parent
for cmd in ['pipeline.py','inspect_case.py DEV-037 search','inspect_case.py DEV-037 decision',
            'inspect_case.py DEV-094 inverse','main.py dev','main.py train','formal.py','main.py replay']:
    print('\n$ python '+cmd,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8',*cmd.split()],cwd=root,check=True)
print('PASS | retrieval, validation, training, historical selection and export')

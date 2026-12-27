import subprocess
from pathlib import PurePosixPath
files = subprocess.check_output(['git','ls-files','-z']).decode().split('\0')
blocked = {'local_data','recordings','models','checkpoints','outputs','artifacts'}
exts = {'.wav','.mp3','.flac','.m4a','.ogg','.pt','.pth','.ckpt','.safetensors','.onnx','.npy','.npz','.sqlite','.db'}
bad = [f for f in files if f and (blocked.intersection(PurePosixPath(f).parts) or PurePosixPath(f).suffix.lower() in exts or PurePosixPath(f).name.startswith('.env'))]
if bad:
    print('Potential private files tracked:', *bad, sep='\n')
    raise SystemExit(1)
print('Tracked path check passed; manual content review still required.')

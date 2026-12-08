"""Public pretrained BERT-small assets; verify exact files used in the experiment."""
from pathlib import Path
import hashlib,urllib.request
FILES = {'config.json': '39d0972d24bd37fc3cd1e56fce9212da613d97dd538822b22ac86c59c4449f8f', 'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3', 'pytorch_model.bin': '3452e7118d4a932c0ca4377b554c0348562d8bfe8f515ba2c0a8b50240119057'}
def main():
 out=Path(__file__).resolve().parent/'assets';out.mkdir(exist_ok=True)
 for name,expected in FILES.items():
  dest=out/name
  if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==expected:
   print('Verified',name);continue
  tmp=out/(name+'.download')
  print('Downloading',name,flush=True)
  urllib.request.urlretrieve('https://huggingface.co/prajjwal1/bert-small/resolve/main/'+name,tmp)
  if hashlib.sha256(tmp.read_bytes()).hexdigest()!=expected:
   tmp.unlink();raise RuntimeError('Checksum mismatch: '+name)
  tmp.replace(dest);print('Verified',name)
if __name__=='__main__':main()

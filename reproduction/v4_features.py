"""Single-image CPU extraction. Labels and metadata are not used by the encoder."""
import io,sys,zipfile
from v4_env import (np,FILES,WEIGHTS,safe_run,read,sha,bytes_sha,rows,unit,task_root,branch_list,
                    branch_data,name_token,token,source,checks)
from PIL import Image
from skimage.feature import hog

def build_encoder():
    import torch
    from torchvision.models import resnet18
    from pathlib import Path
    weights=WEIGHTS
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261230)
    model=resnet18(weights=None)
    model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'),strict=True)
    model.fc=torch.nn.Identity()
    model.eval().requires_grad_(False)
    assert not any(k.training for k in model.modules())
    mu=torch.tensor([.485,.456,.406])[:,None,None]
    sigma=torch.tensor([.229,.224,.225])[:,None,None]
    def encode(a):
        x=torch.from_numpy(a.copy()).float().expand(3,-1,-1)/255
        with torch.inference_mode():return model(((x-mu)/sigma)[None]).numpy()[0]
    return encode
def gradient(a):
    return hog(a/255.,orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2),
               block_norm='L2-Hys',transform_sqrt=False,feature_vector=True,channel_axis=None)
def extract(root,lib,b,enc):
    assert (lib,b) in branch_list()
    k=unit(lib,b)
    m=branch_data(lib,b)
    assert m['gate']=='eligible' and m['second_implementation']['residual_alarms']==0
    dim=6084 if b=='hog' else 512
    bg=rows(lib,b+'_background')
    ps=rows(lib,b+'_pairs')
    requested=[(a['case_token'],a['image_token']) for a in bg]
    requested.extend((p[c],p[v+c]) for p in ps for c in ('a','b') for v in ('t','s'))
    assert len({i for _,i in requested})==len(requested)==m['total']['retained_images']
    meta={r['image_token']:r for r in rows(lib,'technical')}
    mat=np.empty((len(requested),dim),dtype=np.float64)
    with zipfile.ZipFile(FILES[lib],'r') as z:
        g,_,_,_=source(lib,z)
        paths={name_token(lib,n):(token(lib,case),n) for case,ns in g.items() for n in ns}
        for j,(case,i) in enumerate(requested):
            expected,n=paths[i]
            assert case==expected
            a=z.read(n)
            assert bytes_sha(a)==meta[i]['raw']
            with Image.open(io.BytesIO(a)) as im:
                x=im.convert('RGB').convert('L')
                if b=='crop':
                    w,h=x.size
                    x=x.crop((w//10,h//10,w-w//10,h-h//10))
                pix=np.asarray(x.resize((224,224),Image.Resampling.LANCZOS))
                assert pix.dtype==np.uint8 and bytes_sha(pix.tobytes())==meta[i]['crop' if b=='crop' else 'inp']
            v=np.asarray(enc(pix),dtype=np.float64)
            if j==0:assert np.array_equal(enc(pix),v)
            norm=np.linalg.norm(v)
            assert np.isfinite(norm) and norm>0 and v.shape==(dim,)
            mat[j]=v/norm
    assert np.max(abs(np.linalg.norm(mat,axis=1)-1))<1e-12
    checks(root)
    path=root/'features'/(k+'.npz')
    with path.open('xb') as f:np.savez(f,i=np.array([i for _,i in requested]),x=mat)
    print('FEATURES',k,len(mat),dim,'PASS',flush=True)
def main():
    root=task_root(sys.argv[1])
    model=None
    for k in sys.argv[2:]:
        lib,b=k.split('_')
        if b!='hog' and model is None:model=build_encoder()
        extract(root,lib,b,gradient if b=='hog' else model)
if __name__=='__main__':safe_run(main)

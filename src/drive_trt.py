"""Export three trusted checkpoints and build on the target Orin, one process per stage."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

SPECS = {'front':('best.pt',640,'detect'), 'objects':('yolo11n.pt',640,'detect'),
         'skeleton':('yolo11n-pose.pt',320,'pose')}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(folder):
    import onnx
    from ultralytics import YOLO, __version__
    for role,(file,size,task) in SPECS.items():
        source = Path('weights')/file
        target = folder/(role+'.onnx')
        with TemporaryDirectory(dir=folder) as tmp:
            local = Path(tmp)/file
            shutil.copyfile(source,local)
            net = YOLO(str(local))
            if net.task != task:
                raise ValueError(f'{file} requires task {task}')
            meta = dict(names=net.names, task=task, stride=32, batch=1, imgsz=[size,size],
                        version=__version__, args=dict(dynamic=True, nms=False))
            if task=='pose':
                meta['kpt_shape'] = list(net.model.model[-1].kpt_shape)
            graph = Path(net.export(format='onnx',device='cpu',opset=17,simplify=False,
                                    imgsz=size,batch=1,dynamic=True))
            onnx.checker.check_model(str(graph))
            graph.rename(target)
            record=dict(meta=meta,source=file,source_sha256=digest(local),onnx_sha256=digest(target))
            target.with_suffix('.onnx.json').write_text(json.dumps(record,indent=2))
            print('EXPORTED',role,target.stat().st_size,flush=True)

def build(folder,role):
    import tensorrt as trt
    from time import monotonic
    start=monotonic()
    _,size,_ = SPECS[role]
    source=folder/(role+'.onnx')
    spec=json.loads(source.with_suffix('.onnx.json').read_text())
    if spec['onnx_sha256'] != digest(source):
        raise ValueError('ONNX changed')
    target=source.with_suffix('.engine')
    if target.exists():
        raise FileExistsError(target)
    logger=trt.Logger(trt.Logger.WARNING)
    builder=trt.Builder(logger)
    if not builder.platform_has_fast_fp16:
        raise RuntimeError('FP16 unavailable')
    network=builder.create_network(0)
    parser=trt.OnnxParser(network,logger)
    if not parser.parse_from_file(str(source.resolve())):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    cfg=builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.builder_optimization_level=2
    cfg.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,512<<20)
    prof=builder.create_optimization_profile()
    # Ultralytics 8.3 allocates output buffers at OPT. Use the maximum shape
    # to avoid output reallocation on square crops and 640px phone rechecks.
    full=(1,3,size,size)
    prof.set_shape('images',(1,3,32,32),full,full)
    cfg.add_optimization_profile(prof)
    print('BUILD',role,trt.__version__,full,flush=True)
    plan=builder.build_serialized_network(network,cfg)
    if plan is None:
        raise RuntimeError('build failed')
    meta=spec['meta']
    raw=json.dumps(meta).encode()
    with target.with_suffix('.pending').open('wb') as f:
        f.write(len(raw).to_bytes(4,'little'))
        f.write(raw)
        f.write(plan)
    target.with_suffix('.pending').rename(target)
    manifest=dict(format='.engine',sha256=digest(target),source_sha256=digest(source),
                  checkpoint_sha256=spec['source_sha256'],role=role,labels=list(meta['names'].values()),
                  fp16_requested=True,tensorrt=trt.__version__,seconds=round(monotonic()-start,2))
    target.with_suffix('.engine.json').write_text(json.dumps(manifest,indent=2))
    print('BUILT',role,manifest['seconds'],flush=True)



def dashboard_engines(folder):
    """Check all three paired manifests before opening a TensorRT session."""
    paths = {}
    for role in SPECS:
        path = folder / (role + '.engine')
        metadata = json.loads(path.with_suffix('.engine.json').read_text(encoding='utf8'))
        if not (metadata.get('role') == role and metadata.get('format') == '.engine'
                and metadata.get('fp16_requested') is True and path.stat().st_size
                and metadata.get('sha256') == digest(path)):
            raise ValueError('TensorRT 引擎或角色不符：' + role)
        paths[role] = path
    return paths


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--stage',choices=['export',*SPECS])
    args=cli.parse_args()
    if args.stage=='export':
        export(args.folder)
    elif args.stage:
        build(args.folder,args.stage)
    else:
        args.folder.mkdir(parents=True,exist_ok=False)
        for stage in ['export',*SPECS]:
            subprocess.run([sys.executable,'-u',__file__,str(args.folder),'--stage',stage],check=True)

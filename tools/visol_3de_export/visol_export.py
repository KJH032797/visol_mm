# -*- coding: utf-8 -*-
# 3DE4.script.name: VISOL Undistort and Maya Camera
# 3DE4.script.gui: Main Window::3DE4::Export Project
# 3DE4.script.comment: Export current camera and a matching undistorted JPEG sequence.

from __future__ import print_function
import errno
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from multiprocessing.pool import ThreadPool

MODEL = "3DE4 Radial - Standard, Degree 4"
PARAMETERS = ("Distortion - Degree 2", "U - Degree 2", "V - Degree 2",
              "Quartic Distortion - Degree 4", "U - Degree 4", "V - Degree 4",
              "Phi - Cylindric Direction", "B - Cylindric Bending")
TITLE = "VISOL Undistort and Maya Camera"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def finite(values):
    return all(not math.isnan(v) and not math.isinf(v) for v in values)


def extrema(a, b, c, low, high):
    points = [low, high]
    if a and low < -b/(2*a) < high:
        points.append(-b/(2*a))
    return [(a*s+b)*s+c for s in points]


def canvas_for(w, h, fw, fh, coefficients):
    # For an invertible pure radial model each horizontal coordinate
    # increases with x and vice versa. Solve the scale extrema on all edges.
    x2, y2 = fw*fw/(fw*fw+fh*fh), fh*fh/(fw*fw+fh*fh)
    xmax, ymax = 1., 1.
    for k2,k4 in coefficients:
        require(min(extrema(5*k4,3*k2,1,0,x2+y2)) > 0
                and min(extrema(k4,k2,1,0,x2+y2)) > 0, "Radial fold within the plate.")
        xmax = max(xmax, max(extrema(k4,k2,1,x2,x2+y2)))
        ymax = max(ymax, max(extrema(k4,k2,1,y2,x2+y2)))
    return w+2*int(math.ceil(w*(xmax-1)/2+2)), h+2*int(math.ceil(h*(ymax-1)/2+2))


def read_camera(api, sample_range=None):
    from vl_sdv import rot3d, mat3d, VL_APPLY_ZXY
    cam = api.getCurrentCamera()
    require(cam is not None and api.getCameraType(cam)=="SEQUENCE","Select a solved sequence camera.")
    lens = api.getCameraLens(cam)
    require(lens is not None and api.getLensLDModel(lens)==MODEL,"Unsupported lens model.")
    require(tuple(api.getLDModelParameterName(MODEL,i) for i in range(api.getLDModelNoParameters(MODEL)))
            == PARAMETERS,"Unexpected lens parameter order.")
    require(abs(api.getLensLensCenterX(lens)) < 1e-9 and abs(api.getLensLensCenterY(lens)) < 1e-9
            and abs(api.getLensPixelAspect(lens)-1)<1e-9
            and tuple(api.getCameraFOV(cam))==(0,1,0,1),"Unsupported lens offset, pixel aspect or camera FOV.")
    fw,fh = api.getLensFBackWidth(lens),api.getLensFBackHeight(lens)
    w,h = api.getCameraImageWidth(cam),api.getCameraImageHeight(cam)
    fps=api.getCameraFPS(cam)
    require(finite((fw,fh,fps)) and min(w,h,fw,fh,fps)>0 and fps<=240
            and abs(fw/fh-w/float(h))<1e-6,"Invalid FPS, filmback or plate aspect.")
    first,last,step=api.getCameraSequenceAttr(cam)
    count=api.getCameraNoFrames(cam)
    offset=api.getCameraFrameOffset(cam)
    require(step==1 and count>0 and last-first+1==count and first>=0,"Unsupported sequence numbering.")
    lo,hi=api.getCameraCalculationRange(cam) if api.getCameraFrameRangeCalculationFlag(cam) else (1,count)
    if sample_range is not None:
        lo, hi = sample_range  # Explicit range for isolated verification only.
    require(1<=lo<=hi<=count,"Invalid calculation range.")
    project=api.getProjectPath()
    require(project and os.path.basename(os.path.dirname(project)).lower()=="3de",
            "The project must be under <shot>/3de.")
    shot=os.path.dirname(os.path.dirname(os.path.abspath(project)))
    stem=output_stem(project,shot)
    groups=[g for g in api.getPGroupList() if api.getPGroupType(g)=="CAMERA"]
    require(len(groups)==1,"Exactly one camera point group is required.")
    pg=groups[0]
    shift=api.getCameraRollingShutterTimeShift(cam) if api.getCameraRollingShutterEnabledFlag(cam) else 0.0
    require(finite((shift,)) and abs(shift*fps)<=1.0,
            "Rolling shutter shift is invalid or exceeds one camera frame.")
    require(not shift or count>1,"Rolling shutter needs adjacent camera frames.")
    def angles(rotation):
        value = rot3d(mat3d(rotation)).angles(VL_APPLY_ZXY)
        return [value[i]*180.0/math.pi for i in range(3)]
    frames=[]
    prev=None
    for index in range(lo,hi+1):
        focal,focus=api.getCameraFocalLength(cam,index),api.getCameraFocus(cam,index)
        vals=tuple(api.getLensLDAdjustableParameter(lens,p,focal,focus) for p in PARAMETERS)
        require(finite(vals+(focal,)) and focal>0 and all(abs(vals[i])<1e-10 for i in (1,2,4,5,7)),
                "Unsupported decentering, bending or lens value on camera frame %d."%index)
        # Confirm how R5 maps this frame, including dynamic focal/focus coefficients.
        for u,v in [(0,.5),(.5,0),(1,1),(0,0),(.17,1),(1,.23)]:
            r2=(((2*u-1)*fw)**2+((2*v-1)*fh)**2)/(fw*fw+fh*fh)
            k=1+vals[0]*r2+vals[3]*r2*r2
            x,y=api.removeDistortion2D(cam,index,[u,v])
            require(finite((x,y)) and max(abs(x-.5-(u-.5)*k)*w,abs(y-.5-(v-.5)*k)*h)<.1,
                    "R5 mapping is incompatible on camera frame %d."%index)
        plate_name=os.path.basename(api.getCameraFrameFilepath(cam,index) or "")
        path=os.path.join(shot,"images","plate",plate_name)
        source=first+index-1
        number=re.search(r"(\d+)\.jpe?g$",os.path.basename(path),re.I)
        require(number and int(number.group(1))==source and os.path.isfile(path),
                "Plate missing or misnumbered: "+path)
        pos=api.getPGroupPosition3D(pg,cam,index)
        rot=angles(api.getPGroupRotation3D(pg,cam,index))
        if prev is not None:
            rot=[old+(new-old+180)%360-180 for old,new in zip(prev,rot)]
        prev=rot
        require(finite(tuple(pos)+tuple(rot)),"Invalid camera pose.")
        frames.append((source,offset+index-1,path,focal,vals,tuple(pos)+tuple(rot)))
    scene=(tuple(api.getScenePosition3D()),tuple(angles(api.getSceneRotation3D())),api.getSceneScale3D())
    require(finite(scene[0]+scene[1]+(scene[2],)) and scene[2]>0,"Invalid scene transform.")
    return dict(shot=shot,name=re.sub(r"[^A-Za-z0-9_]","_",os.path.basename(shot)),
                output_prefix=stem,api=api,camera=cam,
                w=w,h=h,fw=fw,fh=fh,fps=fps,frames=frames,scene=scene,
                rolling=(api,cam,pg,shift,first,count) if shift else None)


def jpeg_size(path):
    with open(path,"rb") as image:
        require(image.read(2)==b"\xff\xd8","Not a JPEG: "+path)
        while True:
            require(image.read(1)==b"\xff","Invalid JPEG: "+path)
            marker=image.read(1)
            while marker==b"\xff":
                marker=image.read(1)
            require(marker and marker not in (b"\xda",b"\xd9"),"Missing JPEG size: "+path)
            size=struct.unpack(">H",image.read(2))[0]
            require(size>=2,"Invalid JPEG marker: "+path)
            if marker in (b"\xc0",b"\xc1",b"\xc2"):
                h,w=struct.unpack(">HH",image.read(5)[1:])
                return w,h
            image.seek(size-2,1)


def image_name(data, source):
    digits=max(4,len(str(data["frames"][-1][0])))
    return "%s_undistort_%0*d.jpg"%(data["output_prefix"],digits,source)


def warp_frame(warp,data,frame,folder,canvas):
    source,_,plate,focal,values,_=frame
    target=os.path.join(folder,image_name(data,source))
    args=[warp,"-in",plate,"-out",target,"-action","remove_distortion","-model",MODEL,"-parameters"]
    args.extend("%.17g"%v for v in values)
    args.extend(["-filmback","%.17g"%data["fw"],"%.17g"%data["fh"],
                 "-focal_length","%.17g"%(focal*10),"-overscan",str(canvas[0]),str(canvas[1])])
    with tempfile.TemporaryFile() as log:
        proc=subprocess.Popen(args,stdout=log,stderr=log,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        deadline=time.time()+45
        while proc.poll() is None and time.time()<deadline:
            time.sleep(.025)
        if proc.poll() is None:
            proc.kill()
        code=proc.wait()
        if code or not os.path.isfile(target):
            log.seek(0)
            raise RuntimeError("warp4 failed on frame %d: %s"%(source,log.read(1000)))
    require(jpeg_size(target)==canvas,"Output dimensions differ on frame %d."%source)



def rolling_setup(data):
    api, cam, pg, shift, first, count = data["rolling"]
    installed = os.path.join(api.get3DEInstallPath(), "sys_data", "py_scripts",
                             "export_rolling_shutter_nuke_grid_warp.py")
    entry = re.compile(br"(?m)^exportRollingShutterNukeGridWarpGUI\(\)[ \t]*$")
    require(os.path.isfile(installed), "R5 Nuke Grid Warp rolling shutter script is missing.")
    with open(installed, "rb") as source:
        script = source.read().replace(b"\r\n", b"\n")
    matches = list(entry.finditer(script))
    require(len(matches) == 1 and not script[matches[0].end():].strip(),
            "Unsupported R5 Nuke Grid Warp entry point.")
    # Load the stock coordinate function without launching its Nuke dialog.
    namespace = {"tde4": api}
    eval(compile(script[:matches[0].start()], installed, "exec"), namespace)
    correct = namespace.get("removeRollingShutter_grid_warp")
    require(callable(correct), "R5 rolling shutter point function is missing.")

    # The R5 export asks for a single content distance in solve units.
    # Take the median of on-screen solved background point distances.
    points = [(p, api.getPointCalcPosition3D(pg, p)) for p in api.getPointList(pg, 0)
              if api.isPointCalculated3D(pg, p)]
    distances = []
    for index in sorted({1+i*(count-1)//8 for i in range(9)}):
        origin = api.getPGroupPosition3D(pg, cam, index)
        for point, xyz in points:
            u, v = api.getPointPosition2D(pg, point, cam, index)
            if 0 <= u <= 1 and 0 <= v <= 1 and finite(xyz):
                distance = math.sqrt(sum((a-b)**2 for a,b in zip(xyz, origin)))
                if finite((distance,)) and distance > 1e-6:
                    distances.append(distance)
    distances.sort()
    require(distances, "No on-screen solved camera points for rolling shutter content distance.")
    mid = len(distances)//2
    distance = (distances[mid] + distances[(len(distances)-1)//2])/2.0
    return correct, distance


def rolling_grid(data, frame, correct, distance):
    from vl_sdv import vec2d
    api, cam, pg, shift, first, _ = data["rolling"]
    w, h = data["w"], data["h"]
    index = frame[0]-first+1
    args = (pg, data["fw"], data["fh"], 0, 0, 0, 1, 0, 1, shift*data["fps"])
    samples = {}

    def displacement(x, y):
        u, v = float(x)/80, float(y)/48
        if (x,y) not in samples:
            rs = correct(*(args+(vec2d(u,v), distance, index, cam, 1)))
            # Match the stock GridWarp "Apply Distortion" branch: RS first,
            # then remove lens distortion from the corrected coordinate.
            a, b = api.removeDistortion2D(cam, index, rs)
            value = ((a-u)*w, (v-b)*h)  # JPEG rows increase downward.
            require(finite(value), "Invalid R5 rolling shutter map on frame %d." % frame[0])
            samples[x,y] = value
        return samples[x,y]

    # Validate the coarse field against actual R5 edge and cell half-step samples.
    for dx, dy in ((4,4),(2,2)):
        grid = [[displacement(x,y) for x in range(0,81,dx)]
                for y in range(48,-1,-dy)]
        error = 0.0
        for iy in range(0,97,dy):
            row = iy//(2*dy)
            sy = float(iy%(2*dy))/(2*dy)
            for ix in range(0,161,dx):
                col = ix//(2*dx)
                sx = float(ix%(2*dx))/(2*dx)
                if sx == sy == 0:
                    continue
                a, b = grid[row][col], grid[row][min(col+1,len(grid[0])-1)]
                lower = grid[min(row+1,len(grid)-1)]
                c, d = lower[col], lower[min(col+1,len(lower)-1)]
                expected = displacement(ix//2,48-iy//2)
                for k in (0,1):
                    interp = (1-sy)*((1-sx)*a[k]+sx*b[k])+sy*((1-sx)*c[k]+sx*d[k])
                    error = max(error, abs(expected[k]-interp))
        if error <= .12:
            return grid, samples, error
    raise RuntimeError("R5 rolling shutter map exceeds 0.12 px mesh tolerance at frame %d." % frame[0])


def prepare_rolling(data, work, progress):
    correct, distance = rolling_setup(data)
    w, h = data["w"], data["h"]
    pad_x = pad_y = 2
    jobs = []
    max_error = 0.0
    for index, frame in enumerate(data["frames"], 1):
        grid, samples, error = rolling_grid(data, frame, correct, distance)
        max_error = max(error, max_error)
        for (x,y),(dx,dy) in samples.items():
            # Include the entire sampled plate domain, including all four edges.
            pad_x = max(pad_x, int(math.ceil(abs(w*x/80.0+dx-w*.5)-w*.5+2)))
            pad_y = max(pad_y, int(math.ceil(abs(h*(1-y/48.0)+dy-h*.5)-h*.5+2)))
        grid_file = os.path.join(work, "%d.json" % index)
        with open(grid_file, "w") as f:
            json.dump(grid, f, separators=(",",":"))
        jobs.append((frame[2], image_name(data, frame[0]), grid_file))
        if progress:
            require(progress(index),"Export cancelled.")
    canvas = (w+2*pad_x, h+2*pad_y)
    require(canvas[0]<=2*w and canvas[1]<=2*h, "Rolling shutter canvas exceeds twice the source size.")
    return canvas, distance, max_error, jobs


def render_rolling(data, work, jpgs, progress):
    # An isolated Python 3 renderer samples pixels; the R5 host stays Python 2.7.
    worker = os.path.join(data.get("renderer_dir") or os.path.join(data["rolling"][0].get3DEInstallPath(), "sys_data", "py_scripts"),
                          "visol_rs_render.py")
    python = os.environ.get("VISOL_RS_PYTHON") or os.path.join(
        os.environ.get("LOCALAPPDATA",""), "VISOL", "rs-render", "Scripts", "python.exe")
    require(os.path.isfile(python) and os.path.isfile(worker),
            "VISOL rolling shutter renderer is missing; see the tool README.")
    canvas, distance, error, jobs = prepare_rolling(data, work, progress)
    manifest = os.path.join(work, "render.json")
    status = os.path.join(work, "render-status.txt")
    with open(manifest, "w") as f:
        json.dump(dict(jobs=jobs, output=jpgs, size=canvas, input_size=(data["w"],data["h"]), status=status), f)
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen([python, "-I", "-B", worker, manifest], stdout=log, stderr=log,
                                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        start = time.time()
        done = 0
        try:
            while process.poll() is None:
                if os.path.isfile(status):
                    with open(status) as f:
                        value = f.read().strip()
                    if value.isdigit() and int(value)>done:
                        done = int(value)
                        start = time.time()
                if progress:
                    require(progress(len(jobs)+done),"Export cancelled.")
                require(time.time()-start<60,"Rolling shutter renderer made no progress for 60 seconds.")
                time.sleep(.2)
            log.seek(0)
            require(process.returncode==0,"Rolling shutter renderer failed: %s"%log.read(1800))
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
    for _, filename, grid_file in jobs:
        require(jpeg_size(os.path.join(jpgs, filename))==canvas,"Invalid output: "+filename)
        os.remove(grid_file)
    os.remove(manifest)
    os.remove(status)
    shift = data["rolling"][3]
    with open(os.path.join(work,"rolling_shutter.txt"),"w") as f:
        f.write("3DE4 R5 native Nuke Grid Warp coordinates + lens removal\n"
                "Shift: %.17g s (%.12g frames); content distance: %.12g solve units\n"
                "Max sampled mesh interpolation error: %.5g px; canvas: %dx%d\n"
                "Single representative depth; moving subjects and mixed depths can retain residuals.\n"
                %(shift,shift*data["fps"],distance,error,canvas[0],canvas[1]))
    return canvas


def write_mel(path,data,canvas,folder):
    tick=chr(96)
    first,last=data["frames"][0],data["frames"][-1]
    w,h=canvas
    hfa=data["fw"]/2.54*w/data["w"]
    vfa=data["fh"]/2.54*h/data["h"]
    picture=os.path.join(folder,image_name(data,first[0])).replace("\\","/").replace('"','\\"')
    pos,rot,scale=data["scene"]
    lines=[
        "// VISOL: cm transforms, inch filmback, mm focal length.",
        'currentUnit -linear "cm" -angle "deg" -time "%.12gfps";'%data["fps"],
        'string $visRoot = '+tick+'group -em -name "VISOL_Scene"'+tick+';',
        'string $visCam[] = '+tick+('camera -name "VISOL_%s" -hfa %.15g -vfa %.15g -fl %.15g -ncp .01 -fcp 10000 -ff "overscan"'%
                                    (data["name"],hfa,vfa,first[3]*10))+tick+';',
        'xform -zeroTransformPivots -rotateOrder zxy $visCam[0];',
        'parent $visCam[0] $visRoot;',
        'xform -zeroTransformPivots -rotateOrder zxy -translation %.15g %.15g %.15g -scale %.15g %.15g %.15g -rotation %.15g %.15g %.15g $visRoot;'%
        (pos+(scale,scale,scale)+rot),
        'string $visPlane[] = '+tick+'imagePlane -camera $visCam[0]'+tick+';',
        'setAttr ($visPlane[1]+".imageName") -type "string" "%s";'%picture,
        'setAttr ($visPlane[1]+".fit") 4;',
        'setAttr ($visPlane[1]+".displayOnlyIfCurrent") 1;',
        'setAttr ($visPlane[1]+".useFrameExtension") 1;',
        'setAttr ($visPlane[1]+".depth") 4500;',
        'string $visFramePlug = ($visPlane[1]+".frameExtension");',
        'string $visOldFrameSources[] = `listConnections -s true -d false -p true $visFramePlug`;',
        'for ($visOldFrameSource in $visOldFrameSources) { disconnectAttr $visOldFrameSource $visFramePlug; }',
        'expression -s ($visPlane[1]+".frameExtension=frame+(%d)");'%(first[0]-first[1]),
        'setAttr "defaultResolution.width" %d;'%w,
        'setAttr "defaultResolution.height" %d;'%h,
        'setAttr "defaultResolution.deviceAspectRatio" %.15g;'%(w/float(h)),
        'setAttr "defaultResolution.pixelAspect" 1;',
        'playbackOptions -min %d -max %d -ast %d -aet %d;'%(first[1],last[1],first[1],last[1]),
    ]
    for frame in data["frames"]:
        for attr,value in zip(("translateX","translateY","translateZ","rotateX","rotateY","rotateZ"),frame[5]):
            lines.append("setKeyframe -at %s -t %d -v %.15g $visCam[0];"%(attr,frame[1],value))
        lines.append("setKeyframe -at focalLength -t %d -v %.15g $visCam[1];"%(frame[1],frame[3]*10))
    lines.append("currentTime %d;"%first[1])
    lines.append("if (!"+tick+"about -batch"+tick+") { lookThru $visCam[0]; }")
    with open(path,"w") as result:
        result.write("\n".join(lines)+"\n")


def output_stem(project,shot):
    match=re.match(r"^(C[0-9]{3}_T[0-9]{3})_(v[0-9]{2})(?:_w[0-9]{2})?\.3de\Z",
                   os.path.basename(project),re.I)
    require(match,"Expected a saved C001_T001_v01[_w01].3de filename: "+project)
    code,version=match.groups()
    require(code.lower()==os.path.basename(shot).lower(),"Shot folder and project name disagree.")
    return code+"_"+version


def check_conflicts(stem,folders):
    jpg, maya, nk=folders
    sequence=re.compile(re.escape(stem)+r"_undistort_[0-9]+\.jpe?g\Z",re.I)
    conflicts=[os.path.join(jpg,name) for name in os.listdir(jpg) if sequence.match(name)]
    for folder,suffix in ((maya,".mel"),(maya,"_rolling_shutter.txt"),(nk,".nk")):
        path=os.path.join(folder,stem+suffix)
        if os.path.lexists(path):
            conflicts.append(path)
    require(not conflicts,"Output conflict (%d files). Choose another saved vNN version:\n%s"%
            (len(conflicts),"\n".join(conflicts[:4])))


def write_nuke(data,path):
    # Only load R5 v1.6 definitions. The widget callback and menu are below this boundary.
    api,cam=data["api"],data["camera"]
    script=os.path.join(api.get3DEInstallPath(),"sys_data","py_scripts",
                        "export_nuke_LD_3DE4_Lens_Distortion_Node.py")
    with open(script,"rb") as source:
        code=source.read().replace(b"\r\n",b"\n")
    definitions,marker,_=code.partition(b"\ndef set_initial_frame_widget(")
    require(marker and b"# main" not in definitions and b"createCustomRequester" not in definitions
            and b"def exportNukeDewarpNode(" in definitions,"Unsupported R5 Nuke exporter layout.")
    namespace={}
    eval(compile(definitions,script,"exec"),namespace)
    # R5 defaults to Read-node numbering when its initial frame is 1.
    offset=api.getCameraFrameOffset(cam)
    if offset==1:
        offset=api.getCameraSequenceAttr(cam)[0]
    namespace["exportNukeDewarpNode"](cam,offset,path)
    with open(path,"rb") as node:
        content=node.read()
    require(b"LD_3DE4_Radial_Standard_Degree_4 {" in content and
            b"direction undistort" in content and content.rstrip().endswith(b"}"),
            "Invalid R5 Nuke lens node.")


def publish_outputs(pairs):
    # Windows rename fails if the destination already exists, including
    # when something writes it after the preflight. Keep the MEL last.
    require(os.name=="nt","VISOL publication requires Windows no-replace rename.")
    for source, target in pairs:
        require(os.path.isfile(source),"Missing staged file: "+source)
        require(not os.path.lexists(target),"Output already exists: "+target)
    attempted=[]
    try:
        for source,target in pairs:
            attempted.append((source,target))
            os.rename(source,target)
    except BaseException as error:
        remaining=[]
        for source,target in reversed(attempted):
            # A failed rename leaves the private source intact. Only remove
            # destinations whose source was moved out of our own staging.
            if not os.path.lexists(source) and os.path.lexists(target):
                try:
                    os.rename(target,source)
                except OSError as rollback_error:
                    remaining.append("%s (%s)"%(target,rollback_error))
        if remaining:
            raise RuntimeError("Publish failed: %s. Rollback incomplete: %s"%
                               (error,"; ".join(remaining)))
        raise


def export(data,warp,progress=None,workers=3):
    jpg_folder=os.path.join(data["shot"],"images","undistort")
    maya_folder=os.path.join(data["shot"],"maya")
    nk_folder=os.path.join(data["shot"],"nk")
    folders=(jpg_folder,maya_folder,nk_folder)
    prefix=data["output_prefix"]
    for folder in folders:
        require(os.path.isdir(folder),"Required output folder is missing: "+folder)
    check_conflicts(prefix,folders)
    if not data.get("rolling"):
        require(os.path.isfile(warp),"Missing warp4: "+warp)
    for path in list(folders)+([] if data.get("rolling") else [warp])+[f[2] for f in data["frames"]]:
        if isinstance(path,bytes):
            path.decode("ascii")
        else:
            path.encode("ascii")
    for frame in data["frames"]:
        require(jpeg_size(frame[2])==(data["w"],data["h"]),"Plate size changed: "+frame[2])
    canvas=canvas_for(data["w"],data["h"],data["fw"],data["fh"],
                      {(f[4][0],f[4][3]) for f in data["frames"]})
    work=os.path.join(data["shot"],"."+prefix+".staging")
    try:
        os.mkdir(work)
    except OSError as error:
        if error.errno==errno.EEXIST:
            raise RuntimeError("Export active or interrupted staging exists: "+work)
        raise
    pool=None
    try:
        check_conflicts(prefix,folders)
        nk_name=prefix+".nk"
        write_nuke(data,os.path.join(work,nk_name))
        jpgs=os.path.join(work,"jpg")
        os.mkdir(jpgs)
        if data.get("rolling"):
            canvas=render_rolling(data,work,jpgs,progress)
        else:
            pool=ThreadPool(workers)
            result=pool.imap(lambda f:warp_frame(warp,data,f,jpgs,canvas),data["frames"])
            for index,_ in enumerate(result,1):
                if progress:
                    require(progress(index),"Export cancelled.")
            pool.close()
            pool.join()
            pool=None

        names=[image_name(data,frame[0]) for frame in data["frames"]]
        mel_name=prefix+".mel"
        mel_path=os.path.join(maya_folder,mel_name)
        write_mel(os.path.join(work,mel_name),data,canvas,jpg_folder)
        pairs=[(os.path.join(jpgs,name),os.path.join(jpg_folder,name)) for name in names]
        if data.get("rolling"):
            pairs.append((os.path.join(work,"rolling_shutter.txt"),
                          os.path.join(maya_folder,prefix+"_rolling_shutter.txt")))
        pairs.append((os.path.join(work,nk_name),os.path.join(nk_folder,nk_name)))
        pairs.append((os.path.join(work,mel_name),mel_path))
        if progress:
            require(progress(len(names)*(2 if data.get("rolling") else 1)),"Export cancelled.")
        check_conflicts(prefix,folders)
        publish_outputs(pairs)
        return canvas,mel_path
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        shutil.rmtree(work)


def main(api):
    try:
        data=read_camera(api)
        warp=os.path.join(api.get3DEInstallPath(),"bin","warp4.exe")
        api.postProgressRequesterAndContinue(TITLE,"Warping JPEG sequence",len(data["frames"])*(2 if data["rolling"] else 1),"Cancel")
        try:
            size,mel=export(data,warp,lambda i:api.updateProgressRequester(i,"Rolling shutter export step %d"%i if data["rolling"] else "Exported %d frames"%i))
        finally:
            api.unpostProgressRequester()
        jpgs=os.path.join(data["shot"],"images","undistort")
        nk=os.path.join(data["shot"],"nk",data["output_prefix"]+".nk")
        api.postQuestionRequester(TITLE,"%dx%d\nJPG: %s\nNK: %s\nMEL: %s"%(size[0],size[1],jpgs,nk,mel),"OK")
    except Exception as error:
        api.postQuestionRequester(TITLE,"Export stopped: %s"%error,"OK")


if "tde4" in globals():
    main(tde4)


#!/usr/bin/env python3
"""Lossless frame extraction and frame-by-frame visual audit for Steamboat Willie."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EXPECTED_SHA256 = "a93a4f1bcd0248adbe5cdc313f518004f2738ae3a00fbcd947ea38c67b55377f"

def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return p.stdout

def probe(path: Path) -> dict:
    raw = run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,time_base,duration,nb_read_frames",
        "-show_entries", "format=duration", "-of", "json", str(path)])
    data = json.loads(raw)
    if not data.get("streams"): raise RuntimeError("O arquivo não contém uma faixa de vídeo.")
    s = data["streams"][0]
    count = s.get("nb_read_frames")
    if not count or count == "N/A": raise RuntimeError("ffprobe não conseguiu contar os quadros decodificados.")
    parts = (s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1").split("/")
    fps = float(parts[0]) / max(float(parts[1]), 1e-12)
    duration = float(s.get("duration") or data.get("format", {}).get("duration") or 0)
    return {"codec":s.get("codec_name"),"width":int(s["width"]),"height":int(s["height"]),
        "fps":fps,"duration_seconds":duration,"frame_count":int(count),
        "time_base":s.get("time_base"),"avg_frame_rate":s.get("avg_frame_rate")}

def detect_scenes(path: Path, frame_count: int) -> list[tuple[int,int]]:
    try:
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector
        video = open_video(str(path))
        manager = SceneManager()
        manager.add_detector(ContentDetector(threshold=25.0, min_scene_len=8))
        manager.detect_scenes(video, show_progress=True)
        found = manager.get_scene_list()
        scenes = [(max(0,a.get_frames()),min(frame_count,b.get_frames())) for a,b in found]
        scenes = [(a,b) for a,b in scenes if b>a]
        if scenes:
            if scenes[0][0] != 0: scenes.insert(0,(0,scenes[0][0]))
            if scenes[-1][1] < frame_count: scenes.append((scenes[-1][1],frame_count))
            return scenes
    except Exception as e:
        print(f"SceneDetect indisponível; usando detecção por histograma: {e}",file=sys.stderr)
    frames = path.parent / "frames"
    cuts, prev = [0], None
    for idx in range(frame_count):
        img = cv2.imread(str(frames / f"frame_{idx+1:08d}.png"))
        if img is None: raise RuntimeError(f"Falha ao ler o quadro {idx}.")
        hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv],[0,1],None,[32,16],[0,180,0,256])
        cv2.normalize(hist,hist)
        if prev is not None and cv2.compareHist(prev,hist,cv2.HISTCMP_BHATTACHARYYA)>0.48: cuts.append(idx)
        prev=hist
    cuts.append(frame_count)
    return [(cuts[i],cuts[i+1]) for i in range(len(cuts)-1) if cuts[i+1]>cuts[i]]

def create_scene_sheets(frame_dir: Path, scenes: list[tuple[int,int]], out_dir: Path, fps: float) -> None:
    out_dir.mkdir(parents=True,exist_ok=True)
    cell_w,cell_h,label_h,cols=320,180,28,4
    try: font=ImageFont.truetype("DejaVuSans.ttf",14)
    except Exception: font=ImageFont.load_default()
    for sn,(start,end) in enumerate(scenes,1):
        n=min(12,end-start)
        if n<=0: continue
        picks=sorted(set(start+round(i*(end-start-1)/max(1,n-1)) for i in range(n)))
        rows=math.ceil(len(picks)/cols)
        sheet=Image.new("RGB",(cols*cell_w,rows*(cell_h+label_h)),"white")
        draw=ImageDraw.Draw(sheet)
        for k,frame_idx in enumerate(picks):
            p=frame_dir/f"frame_{frame_idx+1:08d}.png"
            im=Image.open(p).convert("RGB")
            im.thumbnail((cell_w,cell_h),Image.Resampling.LANCZOS)
            x,y=(k%cols)*cell_w,(k//cols)*(cell_h+label_h)
            sheet.paste(im,(x+(cell_w-im.width)//2,y+(cell_h-im.height)//2))
            draw.text((x+6,y+cell_h+5),f"frame {frame_idx} | {frame_idx/max(fps,1e-9):.2f}s",fill="black",font=font)
        sheet.save(out_dir/f"scene_{sn:04d}.jpg",quality=92,optimize=True)

def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    args=ap.parse_args()
    src,out=args.input.resolve(),args.output.resolve()
    if not src.is_file(): raise FileNotFoundError(src)
    out.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    if digest!=EXPECTED_SHA256: raise RuntimeError(f"SHA-256 inesperado para o asset da Release: {digest}")
    info=probe(src)
    frames=out/"frames"
    frames.mkdir(exist_ok=True)
    run(["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-y","-i",str(src),
         "-map","0:v:0","-fps_mode","passthrough","-start_number","1","-compression_level","1",
         str(frames/"frame_%08d.png")])
    paths=sorted(frames.glob("frame_*.png"))
    if len(paths)!=info["frame_count"]:
        raise RuntimeError(f"Contagem divergente: ffprobe={info['frame_count']}, PNGs={len(paths)}")
    scenes=detect_scenes(src,info["frame_count"])
    analysis=out/"analysis"
    analysis.mkdir(exist_ok=True)
    with (analysis/"frame_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["frame_index","timestamp_seconds","mean_luma","luma_stddev","laplacian_sharpness","near_grayscale_pixel_ratio"])
        for idx,p in enumerate(paths):
            img=cv2.imread(str(p),cv2.IMREAD_COLOR)
            if img is None: raise RuntimeError(f"Quadro PNG ilegível: {p.name}")
            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            mean_luma=float(np.mean(gray)); luma_std=float(np.std(gray))
            sharp=float(cv2.Laplacian(gray,cv2.CV_64F).var())
            b,g,r=cv2.split(img)
            hi=np.maximum(np.maximum(r,g),b).astype(np.int16)
            lo=np.minimum(np.minimum(r,g),b).astype(np.int16)
            near_gray=float(np.mean((hi-lo)<10))
            w.writerow([idx,idx/max(info["fps"],1e-9),round(mean_luma,3),round(luma_std,3),round(sharp,3),round(near_gray,5)])
    scene_rows=[]
    for i,(a,b) in enumerate(scenes,1):
        scene_rows.append({"scene":i,"start_frame":a,"end_frame_exclusive":b,
            "start_seconds":round(a/max(info["fps"],1e-9),3),
            "end_seconds":round(b/max(info["fps"],1e-9),3),"frame_count":b-a})
    create_scene_sheets(frames,scenes,analysis/"contact_sheets",info["fps"])
    report={"source_file":src.name,"source_sha256":digest,**info,
        "extracted_png_count":len(paths),"all_frames_extracted":len(paths)==info["frame_count"],
        "scene_count":len(scenes),"scenes":scene_rows,
        "analysis_note":"Cada quadro foi lido e teve métricas de luminância, nitidez e crominância calculadas. As folhas de contato mostram amostras ordenadas de cada cena; isso é auditoria visual, não rotulagem semântica automática de todos os objetos."}
    (analysis/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    md=["# Steamboat Willie — extração e auditoria",
        f"- Resolução: {info['width']}×{info['height']}",
        f"- FPS médio: {info['fps']:.6f}",
        f"- Duração: {info['duration_seconds']:.3f} s",
        f"- Quadros esperados por ffprobe: {info['frame_count']}",
        f"- PNGs extraídos: {len(paths)}",
        f"- Cenas detectadas: {len(scenes)}",
        f"- SHA-256 do original: {digest}","",
        "A extração PNG é sem perdas. frame_metrics.csv contém uma linha por quadro; contact_sheets/ contém folhas de contato por cena.",
        "A análise semântica detalhada de personagens/objetos e a colorização temporal ainda são etapas separadas."]
    (analysis/"SUMMARY.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    print("\n".join(md))

if __name__=="__main__": main()

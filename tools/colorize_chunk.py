#!/usr/bin/env python3
"""Colorize one portion of Steamboat Willie with DDColor + optical-flow chroma stabilization."""
from __future__ import annotations
import argparse, hashlib, json, math, subprocess, time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

EXPECTED_SHA256 = "a93a4f1bcd0248adbe5cdc313f518004f2738ae3a00fbcd947ea38c67b55377f"

def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return p.stdout

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def probe_video(path: Path) -> dict:
    raw = run([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,sample_aspect_ratio,display_aspect_ratio,nb_read_frames",
        "-of", "json", str(path)
    ])
    data = json.loads(raw)
    if not data.get("streams"):
        raise RuntimeError("A fonte não contém vídeo.")
    s = data["streams"][0]
    fps = s.get("avg_frame_rate") or s.get("r_frame_rate") or "24000/1001"
    count = s.get("nb_read_frames")
    if not count or count == "N/A":
        raise RuntimeError("Não foi possível contar todos os quadros da fonte.")
    return {
        "width": int(s["width"]), "height": int(s["height"]),
        "fps": fps, "frame_count": int(count),
        "sample_aspect_ratio": s.get("sample_aspect_ratio") or "1:1",
        "display_aspect_ratio": s.get("display_aspect_ratio"),
        "codec": s.get("codec_name"),
    }

def make_session(model: Path, threads: int):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, threads)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])

def load_session(model: Path, threads: int):
    try:
        return make_session(model, threads), model, "native-model-precision"
    except Exception as first_error:
        import onnx
        from onnxconverter_common.float16 import convert_float16_to_float32
        model32 = model.with_name(model.stem + "-fp32.onnx")
        converted = convert_float16_to_float32(onnx.load(str(model)))
        onnx.save(converted, str(model32))
        try:
            return make_session(model32, threads), model32, "converted-fp32-for-cpu"
        except Exception as second_error:
            raise RuntimeError(
                f"Falha no ONNX original ({first_error}) e também no FP32 ({second_error})."
            ) from second_error

def infer_ab(session, input_name: str, output_name: str, bgr: np.ndarray):
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    source_l = lab[:, :, 0].copy()
    gray_lab = np.stack([source_l, np.zeros_like(source_l), np.zeros_like(source_l)], axis=-1)
    gray_rgb = cv2.cvtColor(gray_lab, cv2.COLOR_LAB2RGB)
    model_rgb = cv2.resize(gray_rgb, (512, 512), interpolation=cv2.INTER_AREA)
    tensor = np.transpose(model_rgb, (2, 0, 1))[None].astype(np.float32)
    pred = session.run([output_name], {input_name: tensor})[0]
    if pred.ndim != 4 or pred.shape[1] != 2:
        raise RuntimeError(f"Saída DDColor inesperada: {pred.shape}")
    ab = np.transpose(pred[0], (1, 2, 0)).astype(np.float32)
    ab = cv2.resize(ab, (w, h), interpolation=cv2.INTER_CUBIC)
    return source_l, ab

def make_hist(gray: np.ndarray) -> np.ndarray:
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
    cv2.normalize(hist, hist)
    return hist

def stabilize_ab(current_gray: np.ndarray, current_ab: np.ndarray,
                 previous_gray: np.ndarray | None, previous_ab: np.ndarray | None,
                 previous_hist: np.ndarray | None):
    if previous_gray is None or previous_ab is None or previous_hist is None:
        return current_ab, make_hist(current_gray), False
    current_hist = make_hist(current_gray)
    hist_distance = cv2.compareHist(previous_hist, current_hist, cv2.HISTCMP_BHATTACHARYYA)
    mean_luma_change = float(np.mean(cv2.absdiff(current_gray, previous_gray)))
    if hist_distance > 0.52 and mean_luma_change > 32.0:
        return current_ab, current_hist, True

    # Backward flow maps each current-frame pixel to its location in the previous frame.
    flow = cv2.calcOpticalFlowFarneback(
        current_gray, previous_gray, None,
        pyr_scale=0.5, levels=3, winsize=17, iterations=3,
        poly_n=5, poly_sigma=1.2, flags=0
    )
    h, w = current_gray.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = xx + flow[:, :, 0]
    map_y = yy + flow[:, :, 1]
    warped_ab = cv2.remap(previous_ab, map_x, map_y, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_luma = cv2.remap(previous_gray, map_x, map_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    photometric = np.exp(-np.abs(current_gray.astype(np.float32) - warped_luma.astype(np.float32)) / 23.0)
    magnitude = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
    motion_confidence = np.exp(-np.maximum(magnitude - 18.0, 0.0) / 22.0)
    confidence = np.clip(photometric * motion_confidence, 0.0, 1.0)
    temporal_weight = 0.66 * confidence
    stabilized = current_ab * (1.0 - temporal_weight[:, :, None]) + warped_ab * temporal_weight[:, :, None]
    return stabilized.astype(np.float32), current_hist, False

def lab_to_bgr(source_l: np.ndarray, ab: np.ndarray, original_bgr: np.ndarray) -> np.ndarray:
    # Retain the original luminance and let chroma carry the new color.
    chroma = np.clip(ab, -127.0, 127.0)
    chroma = chroma.copy()
    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    # Keep ink contours near neutral black; this prevents colored halos on line art.
    chroma[gray < 18] *= 0.30
    lab = np.dstack([source_l, chroma]).astype(np.float32)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-video", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--chunk-index", type=int, required=True)
    ap.add_argument("--chunk-count", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup-frames", type=int, default=24)
    ap.add_argument("--output-dir", type=Path, default=Path("."))
    args = ap.parse_args()

    if not 0 <= args.chunk_index < args.chunk_count:
        raise ValueError("chunk-index precisa estar entre 0 e chunk-count-1.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if sha256(args.input_video) != EXPECTED_SHA256:
        raise RuntimeError("SHA-256 do vídeo original não corresponde ao asset esperado.")
    info = probe_video(args.input_video)
    start = info["frame_count"] * args.chunk_index // args.chunk_count
    end = info["frame_count"] * (args.chunk_index + 1) // args.chunk_count
    warm_start = max(0, start - args.warmup_frames)
    session, active_model, precision_mode = load_session(args.model, args.threads)
    input_name, output_name = session.get_inputs()[0].name, session.get_outputs()[0].name

    sar = info["sample_aspect_ratio"].replace(":", "/")
    output_path = args.output_dir / f"color_chunk_{args.chunk_index:02d}.mp4"
    w, h = info["width"], info["height"]
    ffmpeg_cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{w}x{h}",
        "-framerate", info["fps"], "-i", "pipe:0",
        "-vf", f"setsar={sar}", "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
        "-threads:v", "1", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output_path)
    ]
    encoder = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    previous_gray = None
    previous_ab = None
    previous_hist = None
    inference_seconds = []
    frame_written = 0
    started_all = time.perf_counter()
    try:
        for frame_index in range(warm_start, end):
            frame_path = args.frames / f"frame_{frame_index+1:08d}.png"
            bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Quadro não encontrado/ilegível: {frame_path}")
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if float(np.mean(gray)) < 2.5 and float(np.std(gray)) < 1.2:
                source_l = None
                raw_ab = np.zeros((h, w, 2), dtype=np.float32)
                stabilized_ab = raw_ab
                current_hist = make_hist(gray)
                scene_cut = True
            else:
                t0 = time.perf_counter()
                source_l, raw_ab = infer_ab(session, input_name, output_name, bgr)
                inference_seconds.append(time.perf_counter() - t0)
                stabilized_ab, current_hist, scene_cut = stabilize_ab(
                    gray, raw_ab, previous_gray, previous_ab, previous_hist
                )
            if frame_index >= start:
                if source_l is None:
                    color_bgr = bgr
                else:
                    color_bgr = lab_to_bgr(source_l, stabilized_ab, bgr)
                try:
                    encoder.stdin.write(color_bgr.tobytes())
                except BrokenPipeError as exc:
                    raise RuntimeError("FFmpeg encerrou o encoder antes do fim do segmento.") from exc
                frame_written += 1
            if scene_cut:
                previous_gray = None
                previous_ab = None
                previous_hist = None
            else:
                previous_gray = gray
                previous_ab = stabilized_ab
                previous_hist = current_hist
            if frame_index % 100 == 0:
                print(f"Chunk {args.chunk_index+1}/{args.chunk_count}: quadro {frame_index+1}/{info['frame_count']}, "
                      f"renderizados {frame_written}/{end-start}", flush=True)
        encoder.stdin.close()
        stderr = encoder.stderr.read().decode("utf-8", errors="replace")
        rc = encoder.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg encoder falhou ({rc}): {stderr[-5000:]}")
    except Exception:
        try:
            encoder.stdin.close()
        except Exception:
            pass
        encoder.kill()
        raise

    if frame_written != end - start:
        raise RuntimeError(f"Chunk incompleto: escritos={frame_written}, esperados={end-start}")
    total_elapsed = time.perf_counter() - started_all
    report = {
        "chunk_index": args.chunk_index,
        "chunk_count": args.chunk_count,
        "start_frame_zero_based": start,
        "end_frame_exclusive": end,
        "warmup_frames": start - warm_start,
        "frames_written": frame_written,
        "total_source_frames": info["frame_count"],
        "width": w, "height": h,
        "fps": info["fps"],
        "sample_aspect_ratio": info["sample_aspect_ratio"],
        "display_aspect_ratio": info["display_aspect_ratio"],
        "color_model": "DDColor-tiny ONNX",
        "model_sha256": sha256(args.model),
        "active_model": active_model.name,
        "precision_mode": precision_mode,
        "execution_provider": "CPUExecutionProvider",
        "intra_op_threads": args.threads,
        "mean_inference_seconds_per_frame": float(np.mean(inference_seconds)) if inference_seconds else None,
        "total_inference_seconds": float(np.sum(inference_seconds)),
        "total_chunk_seconds": total_elapsed,
        "output_file": output_path.name,
        "output_size_bytes": output_path.stat().st_size,
        "temporal_stabilization": "Farneback optical flow + luminance/flow confidence, 66% previous-frame chroma blend",
        "scene_cut_logic": "grayscale histogram distance plus mean luma change"
    }
    report_path = args.output_dir / f"chunk_report_{args.chunk_index:02d}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)

if __name__ == "__main__":
    main()

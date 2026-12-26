#!/usr/bin/env python3
"""Create a DDColor-tiny CPU preview from selected losslessly extracted frames."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

DEFAULT_INDICES = [1009, 2019, 3028, 4038, 5047, 6057, 7066, 8076, 9085, 10095]

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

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
        # Some CPU Execution Provider builds do not implement float16 kernels.
        # Convert weights to float32 while keeping model I/O semantics unchanged.
        try:
            import onnx
            from onnxconverter_common.float16 import convert_float16_to_float32
            model32 = model.with_name(model.stem + "-fp32.onnx")
            converted = convert_float16_to_float32(onnx.load(str(model)))
            onnx.save(converted, str(model32))
            return make_session(model32, threads), model32, "converted-fp32-for-cpu"
        except Exception as conversion_error:
            raise RuntimeError(
                "Falha ao abrir o ONNX no CPU e também ao converter FP16 para FP32. "
                f"Erro inicial: {first_error}; erro da conversão: {conversion_error}"
            ) from conversion_error

def colorize(session, input_name: str, output_name: str, bgr: np.ndarray):
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    source_l = lab[:, :, 0].copy()
    gray_lab = np.stack([source_l, np.zeros_like(source_l), np.zeros_like(source_l)], axis=-1)
    gray_rgb = cv2.cvtColor(gray_lab, cv2.COLOR_LAB2RGB)
    model_rgb = cv2.resize(gray_rgb, (512, 512), interpolation=cv2.INTER_AREA)
    tensor = np.transpose(model_rgb, (2, 0, 1))[None].astype(np.float32)
    out = session.run([output_name], {input_name: tensor})[0]
    if out.ndim != 4 or out.shape[1] != 2:
        raise RuntimeError(f"Saída ONNX inesperada: {out.shape}")
    ab = np.transpose(out[0], (1, 2, 0)).astype(np.float32)
    ab = cv2.resize(ab, (w, h), interpolation=cv2.INTER_CUBIC)
    result_lab = np.dstack([source_l, ab])
    result_rgb = cv2.cvtColor(result_lab, cv2.COLOR_LAB2RGB)
    result_rgb = np.clip(result_rgb * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)

def create_sheet(paths: list[tuple[int, Path]], out: Path):
    cell_w, cell_h, label_h, cols = 288, 240, 30, 2
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    try: font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except Exception: font = ImageFont.load_default()
    for i, (idx, path) in enumerate(paths):
        im = Image.open(path).convert("RGB")
        im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
        x, y = (i % cols) * cell_w, (i // cols) * (cell_h + label_h)
        sheet.paste(im, (x + (cell_w-im.width)//2, y + (cell_h-im.height)//2))
        draw.text((x+7, y+cell_h+6), f"Quadro original #{idx} — DDColor-tiny", fill="black", font=font)
    sheet.save(out, quality=94, optimize=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--indices", type=int, nargs="*", default=DEFAULT_INDICES)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    session, active_model, precision_mode = load_session(args.model, args.threads)
    inp, out = session.get_inputs()[0].name, session.get_outputs()[0].name
    results, timings = [], []
    for idx in args.indices:
        src = args.frames / f"frame_{idx+1:08d}.png"
        if not src.is_file():
            raise FileNotFoundError(f"Quadro extraído não encontrado: {src}")
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None: raise RuntimeError(f"Falha ao abrir {src}")
        started = time.perf_counter()
        color = colorize(session, inp, out, img)
        timings.append(time.perf_counter() - started)
        dst = args.output / f"frame_{idx+1:08d}_color.png"
        if not cv2.imwrite(str(dst), color):
            raise RuntimeError(f"Falha ao gravar {dst}")
        results.append((idx, dst))
    create_sheet(results, args.output / "ddcolor_preview_contact_sheet.jpg")
    summary = {
        "model": args.model.name,
        "model_sha256": sha256(args.model),
        "active_model": active_model.name,
        "active_model_sha256": sha256(active_model),
        "precision_mode": precision_mode,
        "provider": "CPUExecutionProvider",
        "input_shape": session.get_inputs()[0].shape,
        "output_shape": session.get_outputs()[0].shape,
        "frames_colorized": len(results),
        "indices_zero_based": args.indices,
        "mean_inference_seconds_per_frame": float(np.mean(timings)),
        "total_inference_seconds": float(np.sum(timings)),
        "note": "Amostra técnica; DDColor é colorização de imagem, não propagação temporal. As cores são hipóteses automáticas e precisam de revisão antes de processar o curta completo."
    }
    (args.output / "preview_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()

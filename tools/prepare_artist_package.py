#!/usr/bin/env python3
"""Prepare a layered, keyframe-based colorization package from extracted frames."""
from __future__ import annotations
import argparse, csv, json, shutil, subprocess
from fractions import Fraction
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

TRACKS = {
    "background": "Background / cenário, sem personagens",
    "mickey": "Mickey: corpo, rosto, roupas e acessórios",
    "minnie": "Minnie: corpo, rosto, roupas e acessórios",
    "animals": "Animais e personagens secundários, cada um em camada independente",
    "props": "Objetos, utensílios, instrumentos, veículos e mobiliário",
    "effects": "Água, fumaça, brilho, sombras pintadas e efeitos",
}

def parse_fps(value: str) -> Fraction:
    try:
        fps = Fraction(value)
    except Exception as exc:
        raise argparse.ArgumentTypeError("FPS deve ser um número ou fração, por exemplo 24 ou 24000/1001") from exc
    if fps <= 0:
        raise argparse.ArgumentTypeError("FPS precisa ser maior que zero")
    return fps

def make_contact_sheet(images: list[tuple[int, Path]], dest: Path) -> None:
    thumb_w, thumb_h, label_h, cols = 288, 240, 28, 2
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    for i, (frame_no, path) in enumerate(images):
        im = Image.open(path).convert("RGB")
        im.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x, y = (i % cols) * thumb_w, (i // cols) * (thumb_h + label_h)
        sheet.paste(im, (x + (thumb_w-im.width)//2, y + (thumb_h-im.height)//2))
        draw.text((x+7, y+thumb_h+5), f"Quadro original #{frame_no}", fill="black", font=font)
    sheet.save(dest, quality=92, optimize=True)

def make_ink_overlay(src: Path, dest: Path) -> None:
    gray = ImageOps.grayscale(Image.open(src))
    # Transparent paper; dark original strokes remain on a separate layer.
    alpha = gray.point(lambda p: max(0, min(255, (220-p)*3)))
    ink = Image.new("RGBA", gray.size, (0, 0, 0, 0))
    ink.putalpha(alpha)
    ink.save(dest, optimize=True)

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames-dir", type=Path, required=True, help="Pasta com frame_00000001.png etc.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--start-frame", type=int, required=True, help="Índice de quadro começando em 1")
    ap.add_argument("--end-frame", type=int, required=True, help="Índice final inclusivo, começando em 1")
    ap.add_argument("--keyframe-step", type=int, default=12, help="Intervalo entre quadros-chave; 12 = meio segundo a 24 fps")
    ap.add_argument("--fps", type=parse_fps, default=Fraction(24, 1))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.start_frame < 1 or args.end_frame < args.start_frame or args.keyframe_step < 1:
        ap.error("Use start-frame >= 1, end-frame >= start-frame e keyframe-step >= 1")
    src_dir, out = args.frames_dir, args.output_dir
    if not src_dir.is_dir():
        raise SystemExit(f"Pasta de quadros não encontrada: {src_dir}")
    if out.exists():
        if not args.force:
            raise SystemExit(f"Saída já existe: {out}. Use --force para recriar.")
        shutil.rmtree(out)

    indices = list(range(args.start_frame, args.end_frame + 1))
    source_paths = {i: src_dir / f"frame_{i:08d}.png" for i in indices}
    missing = [str(p) for p in source_paths.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"Faltam {len(missing)} quadros; primeiro ausente: {missing[0]}")

    size = Image.open(source_paths[args.start_frame]).size
    for frame_no, path in source_paths.items():
        with Image.open(path) as im:
            if im.size != size:
                raise SystemExit(f"Resolução diferente no quadro {frame_no}: {im.size} != {size}")

    keyframes = list(range(args.start_frame, args.end_frame + 1, args.keyframe_step))
    if keyframes[-1] != args.end_frame:
        keyframes.append(args.end_frame)

    source_out = out / "source_frames"
    key_orig = out / "keyframes" / "original"
    ink_out = out / "tracks" / "ink_overlay" / "source_frames"
    for directory in (source_out, key_orig, ink_out):
        directory.mkdir(parents=True, exist_ok=True)
    for track in TRACKS:
        (out / "tracks" / track / "keyframes").mkdir(parents=True, exist_ok=True)

    key_set = set(keyframes)
    with (out / "timeline.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence_frame", "original_frame", "time_seconds", "is_keyframe", "source_file"])
        for sequence_idx, frame_no in enumerate(indices):
            src = source_paths[frame_no]
            shutil.copy2(src, source_out / src.name)
            make_ink_overlay(src, ink_out / src.name)
            if frame_no in key_set:
                shutil.copy2(src, key_orig / src.name)
                for track in TRACKS:
                    blank = Image.new("RGBA", size, (0, 0, 0, 0))
                    blank.save(out / "tracks" / track / "keyframes" / f"{src.stem}.png", optimize=True)
            timestamp = float(Fraction(sequence_idx, 1) / args.fps)
            writer.writerow([sequence_idx, frame_no, f"{timestamp:.6f}", str(frame_no in key_set).lower(), src.name])

    key_images = [(n, key_orig / f"frame_{n:08d}.png") for n in keyframes]
    make_contact_sheet(key_images, out / "keyframe_contact_sheet.jpg")

    manifest = {
        "project": "Steamboat Willie — layered colorization test",
        "source_frame_range_inclusive": [args.start_frame, args.end_frame],
        "frame_count": len(indices),
        "resolution": list(size),
        "fps": str(args.fps),
        "keyframe_step": args.keyframe_step,
        "keyframes_original_indices": keyframes,
        "colorization_engines_to_compare": ["LVCD", "AnimeColor"],
        "manual_painting_app": "TVPaint Animation Professional (CTG/layers)",
        "propagation_app": "EbSynth (one separate track per moving element)",
        "tracks": TRACKS,
        "notes": [
            "Blank RGBA track keyframes are templates for manual painting; they are not AI segmentation masks.",
            "Ink overlay is an automatically extracted draft and requires visual cleanup.",
            "Do not composite or publish until reference palette, line preservation and temporal stability pass review."
        ]
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "README.txt").write_text(
        "STEAMBOAT WILLIE — PACOTE DE PINTURA EM CAMADAS\n\n"
        "1. Compare LVCD e AnimeColor usando exatamente os mesmos quadros de referência e line art.\n"
        "2. Escolha uma proposta; não aceite automaticamente cores que alterem os traços originais.\n"
        "3. Abra source_frames e keyframes/original no TVPaint. Defina uma paleta fixa para cada personagem e objeto.\n"
        "4. Pinte cada elemento na sua própria camada RGBA. As pastas tracks/*/keyframes contêm telas transparentes vazias.\n"
        "5. Exporte cada elemento em sequência PNG com transparência. No EbSynth, use a sequência original como guia e propague cada trilha separadamente.\n"
        "6. Corrija manualmente quadros com vazamento, deformação, oclusão ou mudança de pose.\n"
        "7. Componha as trilhas sobre o fundo e recoloque ink_overlay por cima. Preserve áudio e sincronismo originais.\n\n"
        "IMPORTANTE: este pacote prepara a estrutura; não faz segmentação semântica automática nem afirma ter pintado os quadros.\n",
        encoding="utf-8"
    )

    ffmpeg = shutil.which("ffmpeg")
    guide_path = out / "guide_video.mp4"
    if ffmpeg:
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", str(args.fps), "-start_number", str(args.start_frame),
            "-i", str(source_out / "frame_%08d.png"), "-frames:v", str(len(indices)),
            "-c:v", "libx264", "-crf", "12", "-preset", "medium",
            "-pix_fmt", "yuv444p", str(guide_path)
        ]
        subprocess.run(cmd, check=True)
    print(json.dumps({
        "output": str(out), "frames": len(indices), "keyframes": len(keyframes),
        "resolution": size, "guide_video_created": guide_path.exists()
    }, ensure_ascii=False))

if __name__ == "__main__":
    main()

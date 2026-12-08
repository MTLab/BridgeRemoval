import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

from videox_fun.bridge_scheduler import BridgeScheduler
from videox_fun.wan_text_encoder import WanT5EncoderModel
from videox_fun.wan_transformer3d import WanTransformer3DModel
from videox_fun.wan_vae import AutoencoderKLWan


HERE = Path(__file__).resolve().parent
MAX_FRAMES = 81
STEPS = 50
SEED = 42
FPS = 24
SIZES = ((576, 1024), (1024, 576), (768, 768), (672, 896), (896, 672))
BASE_FILES = ("Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/tokenizer.json")


@dataclass(frozen=True)
class Job:
    source: Path
    mask: Path
    prompt: str


BENCHMARK_MEDIA_DIRS = {
    "videos": "BridgeRemoal-Bench-videos",
    "masks": "BridgeRemoal-Bench-masks",
    "BridgeRemoal-Bench-videos": "videos",
    "BridgeRemoal-Bench-masks": "masks",
}


def resolve_media(value, csv_path, data_root):
    path = Path(value.strip())
    if path.is_absolute():
        candidates = (path,)
    else:
        prefix = path.parts[:1] if path.parts[:1] == ("BridgeRemoval-Bench",) else ()
        relative = Path(*path.parts[len(prefix):])
        variants = [relative]
        if prefix and relative.parts:
            alternate_dir = BENCHMARK_MEDIA_DIRS.get(relative.parts[0])
            if alternate_dir:
                variants.append(Path(alternate_dir, *relative.parts[1:]))

        if data_root is None:
            roots = (csv_path.parent.joinpath(*prefix), csv_path.parent, csv_path.parent.parent.joinpath(*prefix))
        else:
            roots = (data_root, data_root.joinpath(*prefix))
        candidates = tuple(root / variant for variant in variants for root in roots)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.absolute()
    raise FileNotFoundError(f"{value} (searched {', '.join(map(str, candidates))})")


def read_jobs(csv_path, data_root, limit):
    jobs = []
    names = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        required = {"video_path", "mask_path", "prompt_local_0"}
        missing = required.difference(rows.fieldnames or ())
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        for row in rows:
            if not all(row[column] and row[column].strip() for column in required):
                raise ValueError(f"Missing video, mask, or prompt at CSV line {rows.line_num}")
            source = resolve_media(row["video_path"], csv_path, data_root)
            mask = resolve_media(row["mask_path"], csv_path, data_root)
            if source.name in names:
                raise ValueError(f"Duplicate output filename: {source.name}")
            if source.suffix.lower() != ".mp4":
                raise ValueError(f"Expected an MP4 input: {source}")
            names.add(source.name)
            jobs.append(Job(source, mask, f"Remove the [{row['prompt_local_0'].strip()}] in the video."))
            if len(jobs) == limit:
                break
    if not jobs:
        raise ValueError(f"No samples in {csv_path}")
    return jobs


def decode_resized(reader, count, size, channels):
    chunks = []
    for start in range(0, count, 8):
        frames = reader.get_batch(list(range(start, min(start + 8, count)))).asnumpy()
        frames = torch.from_numpy(frames[..., :channels]).permute(0, 3, 1, 2).float()
        chunks.append(F.interpolate(frames, size=size, mode="bilinear", align_corners=False))
    return torch.cat(chunks)


def preprocess(job):
    # 先初始化 PyTorch CUDA，再加载 Decord，避免动态库冲突。
    from decord import VideoReader

    video_reader = VideoReader(str(job.source), num_threads=2)
    mask_reader = VideoReader(str(job.mask), num_threads=2)
    count = min(len(video_reader), MAX_FRAMES)
    if count < 1:
        raise ValueError(f"No frames in {job.source}")
    # Wan VAE 按 4N+1 帧编码，视频和 mask 使用相同的帧索引。
    count = 1 + ((count - 1) // 4) * 4
    if len(mask_reader) < count:
        raise ValueError(f"{job.mask} has {len(mask_reader)} frames, expected at least {count}")
    height, width = video_reader[0].shape[:2]
    size = min(SIZES, key=lambda item: abs(height / width - item[0] / item[1]))

    video = decode_resized(video_reader, count, size, 3) / 127.5 - 1.0
    mask = decode_resized(mask_reader, count, size, 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = np.stack([cv2.dilate(frame[0].numpy(), kernel, iterations=3) for frame in mask])
    mask = 1.0 - torch.from_numpy(mask) / 255.0
    mask = mask[None, None].expand(1, 3, -1, -1, -1).contiguous()
    return video.permute(1, 0, 2, 3).unsqueeze(0), mask


def write_video(video, output_path):
    frames = ((video[0].float().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8)
    frames = frames.permute(1, 2, 3, 0).contiguous().cpu().numpy()
    height, width = frames.shape[1:3]
    with tempfile.TemporaryDirectory(dir=output_path.parent, prefix=".bridgeremoval-") as directory:
        staging = Path(directory) / output_path.name
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
                "-framerate", str(FPS), "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(staging),
            ],
            input=frames.tobytes(),
            check=True,
        )
        # 输出文件与临时写入位于同一目录，编码成功后再更新正式文件。
        staging.replace(output_path)


def load_weights(model, weights, device):
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)


class BridgeRemoval:
    def __init__(self, base_model_dir, checkpoint):
        self.device = torch.device("cuda:0")
        with torch.device("meta"):
            transformer = WanTransformer3DModel()
            vae = AutoencoderKLWan()
            text_encoder = WanT5EncoderModel(
                vocab=256384, dim=4096, dim_attn=4096, dim_ffn=10240,
                num_heads=64, num_layers=24, num_buckets=32, shared_pos=False, dropout=0.0,
            )
        print(f"Loading BridgeRemoval checkpoint: {checkpoint}", flush=True)
        self.transformer = load_weights(transformer, load_file(str(checkpoint)), self.device)

        print("Loading Wan VAE and UMT5 weights", flush=True)
        weights = torch.load(base_model_dir / "Wan2.1_VAE.pth", map_location="cpu", weights_only=True)
        self.vae = load_weights(vae, {f"model.{key}": value for key, value in weights.items()}, self.device)
        del weights
        text_weights = torch.load(
            base_model_dir / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", weights_only=True
        )
        self.text_encoder = load_weights(text_encoder, text_weights, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_dir / "google/umt5-xxl", local_files_only=True
        )
        self.scheduler = BridgeScheduler(self.device)

    def encode_prompt(self, prompt):
        tokens = self.tokenizer(
            prompt, padding="max_length", max_length=512, truncation=True, return_tensors="pt"
        )
        length = int(tokens.attention_mask.sum())
        tokens = tokens.to(self.device)
        return self.text_encoder(tokens.input_ids, attention_mask=tokens.attention_mask)[0][:, :length]

    @torch.inference_mode()
    def run(self, job):
        video, mask = preprocess(job)
        video = video.to(self.device, dtype=torch.bfloat16)
        mask = mask.to(self.device, dtype=torch.bfloat16)
        vae_generator = torch.Generator(device=self.device).manual_seed(SEED)
        bridge_generator = torch.Generator(device=self.device).manual_seed(SEED)
        source = self.vae.encode(video, vae_generator)
        mask_latents = self.vae.encode(mask, vae_generator)
        source_latents = self.vae.encode(video, vae_generator)
        del video, mask

        prompt_embeds = self.encode_prompt(job.prompt)
        timesteps = np.linspace(self.scheduler.timesteps - 1, 0, STEPS, dtype=int).tolist()
        sample = source
        next_timesteps = timesteps[1:] + [None]
        for timestep, next_timestep in tqdm(zip(timesteps, next_timesteps), total=STEPS, desc="Bridge sampling"):
            aligned_sample, aligned_t = self.scheduler.align_marginal_and_timesteps(sample, timestep, source)
            velocity = self.transformer(aligned_sample, aligned_t, prompt_embeds, mask_latents, source_latents)
            sample = self.scheduler.step(velocity, timestep, next_timestep, sample, source, bridge_generator)
            sample = sample.to(torch.bfloat16)
        return self.vae.decode(sample)


def main():
    parser = argparse.ArgumentParser(description="Single-GPU BridgeRemoval inference")
    parser.add_argument("--csv", type=Path, default=HERE / "BridgeRemoval-Bench.csv", help="Benchmark CSV")
    parser.add_argument("--data-root", type=Path, help="Dataset directory containing the video and mask folders")
    parser.add_argument("--base-model-dir", type=Path, default=HERE / "base_model", help="Wan VAE, UMT5 and tokenizer")
    parser.add_argument("--checkpoint", type=Path, default=HERE / "BridgeRemoval.safetensors")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Process only the first N CSV rows")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    for filename in BASE_FILES:
        if not (args.base_model_dir / filename).is_file():
            parser.error(f"base model file not found: {args.base_model_dir / filename}")
    try:
        jobs = read_jobs(args.csv.resolve(), args.data_root, args.limit)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("a CUDA GPU with BF16 support is required on cuda:0")

    inputs = {path.resolve() for job in jobs for path in (job.source, job.mask)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets = [args.output_dir / job.source.name for job in jobs]
    if any(path.resolve() in inputs for path in targets):
        parser.error("--output-dir must not overwrite any input video or mask")

    runner = BridgeRemoval(args.base_model_dir, args.checkpoint)
    failures = 0
    for index, (job, output_path) in enumerate(zip(jobs, targets), 1):
        print(f"[{index}/{len(jobs)}] {job.source.name}", flush=True)
        try:
            video = runner.run(job)
            write_video(video, output_path)
            del video
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            failures += 1
            print(f"Failed: {job.source.name}: {error}", flush=True)
            if isinstance(error, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            continue
        print(f"Saved: {output_path}", flush=True)
    if failures:
        raise SystemExit(f"{failures} of {len(jobs)} videos failed")


if __name__ == "__main__":
    main()

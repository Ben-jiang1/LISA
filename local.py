import argparse
import json
import os
import re
import sys
from typing import Iterable, List, Optional, Set, Tuple


def _try_import_qwen2_5_vl_model():
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration  # type: ignore

        return Qwen2_5_VLForConditionalGeneration
    except Exception:
        # Fallback for environments where the explicit class is not exposed.
        try:
            from transformers import AutoModelForVision2Seq  # type: ignore

            return AutoModelForVision2Seq
        except Exception:
            from transformers import AutoModelForCausalLM  # type: ignore

            return AutoModelForCausalLM


def _infer_image_id_from_filename(filename: str) -> int:
    """Infer COCO image_id from filenames like COCO_val2014_000000310196.jpg."""
    base = os.path.basename(filename)
    m = re.search(r"_(\d{6,12})(?:\.[a-zA-Z0-9]+)?$", base)
    if not m:
        raise ValueError(f"Cannot infer COCO image_id from filename: {filename}")
    return int(m.group(1))


def _default_image_list_path() -> str:
    return os.path.join(os.path.dirname(__file__), "eval", "chair", "coco_pope_popular.jsonl")


def _resolve_image_folder(explicit: Optional[str]) -> str:
    if explicit:
        return os.path.expanduser(explicit)

    for env_key in [
        "COCO_IMAGE_FOLDER",
        "COCO_VAL2014_DIR",
        "COCO2014_VAL_DIR",
        "COCO_VAL_DIR",
    ]:
        env_val = os.environ.get(env_key)
        if env_val:
            return os.path.expanduser(env_val)

    candidates = [
        os.path.join(os.path.dirname(__file__), "data", "coco", "val2014"),
        os.path.join(os.path.dirname(__file__), "coco", "val2014"),
        os.path.join(os.path.dirname(__file__), "val2014"),
        os.path.join(os.path.dirname(__file__), "datasets", "coco", "val2014"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path

    raise SystemExit(
        "找不到 COCO val2014 图片目录。请通过 --image-folder 指定，或设置环境变量 COCO_IMAGE_FOLDER / COCO_VAL2014_DIR。"
    )


def _load_unique_images_from_jsonl(jsonl_path: str) -> List[str]:
    """Load unique image filenames from a POPE-style jsonl (expects key: image)."""
    images: List[str] = []
    seen: Set[str] = set()

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            img = obj.get("image")
            if not img:
                continue
            if img in seen:
                continue
            seen.add(img)
            images.append(img)

    return images


def _list_images_in_folder(image_folder: str) -> List[str]:
    """Fallback: list COCO-style filenames from folder."""
    names = []
    for name in os.listdir(image_folder):
        if name.lower().startswith("coco_val2014_") and name.lower().endswith((".jpg", ".jpeg", ".png")):
            names.append(name)
    names.sort()
    return names


def _load_completed_image_ids(answers_file: str) -> Set[int]:
    completed: Set[int] = set()
    if not os.path.exists(answers_file):
        return completed

    with open(answers_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "image_id" in obj:
                    completed.add(int(obj["image_id"]))
            except Exception:
                continue
    return completed


def _build_generation_kwargs(args) -> dict:
    kwargs = {
        "max_new_tokens": args.max_new_tokens,
    }

    if args.decode_mode == "greedy":
        kwargs.update({"do_sample": False, "num_beams": 1})
    elif args.decode_mode == "beam":
        kwargs.update({"do_sample": False, "num_beams": args.num_beams})
    elif args.decode_mode == "sample":
        kwargs.update(
            {
                "do_sample": True,
                "temperature": max(args.temperature, 1e-5),
                "top_p": args.top_p,
                "num_beams": 1,
            }
        )
    elif args.decode_mode == "dola":
        kwargs.update({"do_sample": False, "num_beams": 1})
        if args.start_layer >= args.end_layer:
            raise ValueError("dola 模式下要求 start-layer < end-layer")
        kwargs["dola_layers"] = list(range(args.start_layer, args.end_layer))
        # Some transformer forks require an explicit generation_mode. Try if available.
        try:
            from transformers.generation.utils import GenerationMode  # type: ignore

            if hasattr(GenerationMode, "DOLA_GENERATION"):
                kwargs["generation_mode"] = GenerationMode.DOLA_GENERATION
        except Exception:
            pass
    else:
        raise ValueError(f"Unknown decode mode: {args.decode_mode}")

    return kwargs


def _generate_caption(model, processor, image_path: str, prompt: str, device: str, gen_kwargs: dict) -> str:
    from PIL import Image
    import torch

    image = Image.open(image_path).convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **gen_kwargs)

    # Trim the prompt tokens (HF generate usually returns full sequences)
    if hasattr(inputs.get("input_ids"), "shape") and hasattr(generated_ids, "shape"):
        prompt_len = inputs["input_ids"].shape[-1]
        if generated_ids.shape[-1] >= prompt_len:
            generated_ids = generated_ids[:, prompt_len:]

    caption = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    caption = caption.strip()
    return caption


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--answers-file", type=str, required=True, help="输出 jsonl（chair.py 可直接读取）")
    parser.add_argument(
        "--image-list",
        type=str,
        default=_default_image_list_path(),
        help="输入 jsonl，默认 eval/chair/coco_pope_popular.jsonl（会从其中的 image 字段去重取图）",
    )
    parser.add_argument(
        "--image-folder",
        type=str,
        default=None,
        help="COCO val2014 图片目录（若不填，会尝试从环境变量/常见相对路径推断）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="HuggingFace 模型名或本地路径",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Describe the image in English with a short, factual caption.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default="",
        help='传给 from_pretrained 的 device_map；可用 "auto" 或 JSON 字符串（例如 {"": 0}）。不为空时会忽略 --device 的手动搬运。',
    )

    parser.add_argument("--decode-mode", type=str, required=True, choices=["greedy", "beam", "sample", "dola"])
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--start-layer", type=int, default=0)
    parser.add_argument("--end-layer", type=int, default=0)

    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-images", type=int, default=0, help=">0 时只跑前 N 张（用于快速自测）")
    parser.add_argument("--skip-existing", action="store_true", help="若 answers-file 已存在则跳过已完成 image_id")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)

    image_folder = _resolve_image_folder(args.image_folder)
    if not os.path.isdir(image_folder):
        raise SystemExit(f"image-folder 不存在：{image_folder}")

    image_list_path = os.path.expanduser(args.image_list) if args.image_list else ""
    if image_list_path and os.path.exists(image_list_path):
        images = _load_unique_images_from_jsonl(image_list_path)
    else:
        images = _list_images_in_folder(image_folder)
        if not images:
            raise SystemExit(
                "未找到可用图片列表：image-list 不存在且 image-folder 下也没匹配到 COCO_val2014_*.jpg"
            )

    if args.max_images and args.max_images > 0:
        images = images[: args.max_images]

    # Device
    device = args.device
    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    # Seeding
    try:
        import torch

        torch.manual_seed(args.seed)
    except Exception:
        pass

    # Lazy import to keep CLI responsive
    from transformers import AutoProcessor
    import torch

    ModelCls = _try_import_qwen2_5_vl_model()
    model_kwargs = {"torch_dtype": "auto"}
    if args.device_map:
        if args.device_map.strip().lower() == "auto":
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["device_map"] = json.loads(args.device_map)

    model = ModelCls.from_pretrained(args.model, **model_kwargs)
    if not args.device_map:
        model.to(device)
    model.eval()

    processor = AutoProcessor.from_pretrained(args.model)
    gen_kwargs = _build_generation_kwargs(args)

    # Align inputs device to where the model expects them.
    try:
        model_device = next(model.parameters()).device
        device = str(model_device)
    except Exception:
        pass

    completed = _load_completed_image_ids(answers_file) if args.skip_existing else set()

    num_done = 0
    with open(answers_file, "a", encoding="utf-8") as out_f:
        for img_name in images:
            image_id = _infer_image_id_from_filename(img_name)
            if image_id in completed:
                continue

            image_path = os.path.join(image_folder, img_name)
            if not os.path.exists(image_path):
                print(f"[WARN] 图片不存在，跳过: {image_path}")
                continue

            try:
                caption = _generate_caption(
                    model=model,
                    processor=processor,
                    image_path=image_path,
                    prompt=args.prompt,
                    device=device,
                    gen_kwargs=gen_kwargs,
                )
            except Exception as e:
                print(f"[ERROR] 生成失败: {img_name} -> {e}")
                continue

            rec = {
                "image_id": image_id,
                "caption": caption,
                "image": img_name,
                "model_id": args.model,
                "metadata": {
                    "decode_mode": args.decode_mode,
                },
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            num_done += 1
            if num_done <= 3:
                print(f"[DEBUG] {img_name} -> {caption}")

    print(f"Finished. Wrote {num_done} captions to: {answers_file}")


if __name__ == "__main__":
    # Ensure repo root is on sys.path so the vendored transformers/ can be imported if present.
    repo_root = os.path.dirname(os.path.abspath(__file__))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    main()

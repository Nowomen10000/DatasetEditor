from model_manager import is_model_downloaded, get_model_file_paths, ensure_timm_model_downloaded
from utils import ws_safe_send, ws_error_payload
from PIL import Image, ImageFile
from pathlib import Path
from tqdm import tqdm
import onnxruntime as ort
import pandas as pd
import numpy as np
import websockets
import asyncio
import torch
import gc

ONNX_EXTENSIONS = (".onnx",)
TIMM_EXTENSIONS = (".safetensors", ".bin", ".pth", ".pt", ".ckpt")


class LabelData:
    def __init__(self, names: list[str], general: list[int], character: list[int]):
        self.names: list[str] = names
        self.general: list[int] = general
        self.character: list[int] = character


class ModelInputSpec:
    def __init__(self, input_name: str, target_size: int, layout: str, output_name: str):
        self.input_name = input_name
        self.target_size = target_size
        self.layout = layout
        self.output_name = output_name


class TaggerModelBase:
    def __init__(self, tag_data: LabelData):
        self.tag_data = tag_data

    def predict(self, image: ImageFile.ImageFile) -> np.ndarray:
        raise NotImplementedError

    def cleanup(self):
        pass


class OnnxTaggerModel(TaggerModelBase):
    def __init__(self, session: ort.InferenceSession, tag_data: LabelData, input_spec: ModelInputSpec):
        super().__init__(tag_data)
        self.session = session
        self.input_spec = input_spec

    def predict(self, image: ImageFile.ImageFile) -> np.ndarray:
        processed_image = prepare_image(image, self.input_spec)
        preds = self.session.run([self.input_spec.output_name], { self.input_spec.input_name: processed_image })[0]
        return to_probabilities(preds)

    def cleanup(self):
        del self.session
        gc.collect()


class TimmTaggerModel(TaggerModelBase):
    def __init__(self, model: torch.nn.Module, tag_data: LabelData, target_size: int, mean: tuple[float, float, float], std: tuple[float, float, float], device: torch.device):
        super().__init__(tag_data)
        self.model = model
        self.target_size = target_size
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.device = device

    def predict(self, image: ImageFile.ImageFile) -> np.ndarray:
        tensor = self._prepare_tensor(image)

        with torch.inference_mode():
            output = self.model(tensor)
            probs = torch.sigmoid(output)

        return probs.flatten().cpu().numpy().astype(np.float32)

    def _prepare_tensor(self, image: ImageFile.ImageFile) -> torch.Tensor:
        canvas = Image.new("RGB", image.size, (255, 255, 255))
        canvas.paste(image, mask=image.split()[3] if image.mode == "RGBA" else None)
        prepared_image = canvas.convert("RGB")

        max_dim = max(prepared_image.size)
        pad_left = (max_dim - prepared_image.size[0]) // 2
        pad_top = (max_dim - prepared_image.size[1]) // 2

        padded_image = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        padded_image.paste(prepared_image, (pad_left, pad_top))
        padded_image = padded_image.resize((self.target_size, self.target_size), Image.Resampling.LANCZOS)

        image_array = np.asarray(padded_image, dtype=np.float32) / 255.0
        image_array = (image_array - self.mean) / self.std
        image_array = image_array.transpose((2, 0, 1))

        return torch.from_numpy(image_array).unsqueeze(0).to(self.device)

    def cleanup(self):
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


async def tag_images(websocket: websockets.ServerConnection, images: list[str], tagger_models: list[dict], remove_underscores: bool, disable_character_threshold: bool, tags_ignored: list[str]):
    for tagger_model in tagger_models:
        model_repo = tagger_model.get("repo_id", "")
        model_file = tagger_model.get("model_file", "")
        model_tags_file = tagger_model.get("tags_file", "")
        general_threshold = float(tagger_model.get("general_threshold", 0.25))
        character_threshold = float(tagger_model.get("character_threshold", 0.35))

        if not is_model_downloaded(model_repo, model_file, model_tags_file):
            print(f"{model_repo} not found in the cache repository, model skipped")
            continue

        print(f"Loading {model_repo} model...")
        try:
            tagger = load_model(model_repo, model_file, model_tags_file)
        except Exception as e:
            print(f"Failed to load {model_repo}: {e}")
            await ws_safe_send(websocket, { "type": "error" } | ws_error_payload(f"Failed to load {model_repo}", str(e)))
            continue

        with tqdm(desc=f"Autotagging images with {model_repo}...", ascii=" ##########", bar_format="{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}", colour="green", total=len(images)) as pbar:
            for image in images:
                image_path = Path(image)
                if not image_path.exists():
                    print(f"{image} not found, skipping")
                    pbar.update(1)
                    continue

                try:
                    with Image.open(image_path) as img:
                        scores = tagger.predict(img)
                        processed_tags = process_predictions(scores, tagger.tag_data, general_threshold, character_threshold, remove_underscores, tags_ignored, disable_character_threshold)

                        response = {
                            "type": "result",
                            "file": image_path.as_posix(),
                            "tags": processed_tags
                        }

                        await ws_safe_send(websocket, response)
                        await asyncio.sleep(0)
                        pbar.update(1)
                except websockets.exceptions.ConnectionClosed:
                    pbar.write("Client disconnected, stopping tagging")
                    tagger.cleanup()
                    return
                except Exception as e:
                    print(f"Failed to tag {image}: {e}")
                    pbar.update(1)
                    await ws_safe_send(websocket, { "type": "error" } | ws_error_payload(f"Error tagging {image}", str(e)))

        tagger.cleanup()

    try:
        print("Tagging finished")
        await ws_safe_send(websocket, { "type": "done" })
    except websockets.exceptions.ConnectionClosed:
        pass


def is_onnx_model_file(model_filename: str) -> bool:
    return model_filename.lower().endswith(ONNX_EXTENSIONS)


def load_model(model_repo: str, model_filename: str, tags_filename: str) -> TaggerModelBase:
    if is_onnx_model_file(model_filename):
        return load_onnx_model(model_repo, model_filename, tags_filename)
    return load_timm_model(model_repo, model_filename, tags_filename)


def load_tag_data(model_repo: str, model_filename: str, tags_filename: str):
    model_path, csv_path = get_model_file_paths(model_repo, model_filename, tags_filename)
    if model_path is None or csv_path is None:
        print(f"There are files missing for the {model_repo} model, delete it and redownload")
        raise RuntimeError(f"Missing model files for {model_repo}")

    try:
        csv_content = pd.read_csv(csv_path, keep_default_na=False)
    except Exception as e:
        print(f"Failed to load tags csv: {e}")
        raise

    names = csv_content["name"].fillna("").astype(str).tolist()
    tag_data = LabelData(
        names=names,
        general=list(np.where(csv_content["category"] == 0)[0]),
        character=list(np.where(csv_content["category"] == 4)[0]),
    )

    return model_path, tag_data


def load_onnx_model(model_repo: str, model_filename: str, tags_filename: str) -> OnnxTaggerModel:
    model_path, tag_data = load_tag_data(model_repo, model_filename, tags_filename)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    try:
        model = ort.InferenceSession(model_path, providers=providers)
        input_meta = model.get_inputs()[0]
        input_shape = input_meta.shape

        if len(input_shape) != 4:
            raise ValueError(f"Unsupported input rank for {model_repo}: {input_shape}")

        def as_int(value):
            return value if isinstance(value, int) else None

        dim1 = as_int(input_shape[1])
        dim2 = as_int(input_shape[2])
        dim3 = as_int(input_shape[3])

        if dim1 in (1, 3, 4):
            layout = "NCHW"
            target_size = dim2 or dim3 or 448
        elif dim3 in (1, 3, 4):
            layout = "NHWC"
            target_size = dim1 or dim2 or 448
        else:
            layout = "NHWC"
            target_size = dim2 or dim1 or 448

        expected_tags = len(tag_data.names)
        matched_output = None

        for output_meta in model.get_outputs():
            output_shape = output_meta.shape
            output_name = output_meta.name
            output_size = None

            for dim in reversed(output_shape):
                if isinstance(dim, int):
                    output_size = dim
                    break

            if output_size == expected_tags and not "logits" in output_name:
                matched_output = output_meta
                break

        if matched_output is None:
            available = [(output.name, output.shape) for output in model.get_outputs()]
            raise ValueError(f"No model output matches tags csv rows ({expected_tags}) for {model_repo}. Available outputs: {available}")

        input_spec = ModelInputSpec(input_name=input_meta.name, target_size=target_size, layout=layout, output_name=matched_output.name)

        print(f"Loaded {model_repo} with input shape {input_shape} -> layout={layout}, target_size={target_size}, output={matched_output.name}")
    except Exception as e:
        print(f"Failed to initialise model: {e}")
        raise

    return OnnxTaggerModel(session=model, tag_data=tag_data, input_spec=input_spec)


def load_timm_model(model_repo: str, model_filename: str, tags_filename: str) -> TimmTaggerModel:
    try:
        import timm
    except ImportError as e:
        raise RuntimeError("timm is required to load non-ONNX models. Reinstall the autotagger dependencies.") from e

    _, tag_data = load_tag_data(model_repo, model_filename, tags_filename)

    try:
        ensure_timm_model_downloaded(model_repo)
    except Exception as e:
        print(f"Failed to ensure timm model files for {model_repo}: {e}")
        raise

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        model = timm.create_model(f"hf-hub:{model_repo}", pretrained=True)
        model.eval()
        model = model.to(device)

        data_config = timm.data.resolve_data_config({}, model=model)
        input_size = data_config.get("input_size", (3, 448, 448))
        target_size = int(input_size[-1])
        mean = tuple(float(x) for x in data_config.get("mean", (0.485, 0.456, 0.406)))
        std = tuple(float(x) for x in data_config.get("std", (0.229, 0.224, 0.225)))

        try:
            num_classes = int(model.num_classes) if hasattr(model, "num_classes") else len(tag_data.names)
        except Exception:
            num_classes = len(tag_data.names)

        if num_classes != len(tag_data.names):
            print(f"Warning: model output count ({num_classes}) does not match tags csv rows ({len(tag_data.names)}) for {model_repo}")

        print(f"Loaded {model_repo} (timm) with target_size={target_size}, mean={mean}, std={std}, device={device.type}")
    except Exception as e:
        print(f"Failed to initialise timm model: {e}")
        raise

    return TimmTaggerModel(model=model, tag_data=tag_data, target_size=target_size, mean=mean, std=std, device=device)


def prepare_image(image: ImageFile.ImageFile, input_spec: ModelInputSpec) -> np.ndarray:
    canvas = Image.new("RGB", image.size, (255, 255, 255))
    canvas.paste(image, mask=image.split()[3] if image.mode == "RGBA" else None)
    prepared_image = canvas.convert("RGB")

    max_dim = max(prepared_image.size)
    pad_left = (max_dim - prepared_image.size[0]) // 2
    pad_top = (max_dim - prepared_image.size[1]) // 2

    padded_image = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
    padded_image.paste(prepared_image, (pad_left, pad_top))
    padded_image = padded_image.resize((input_spec.target_size, input_spec.target_size), Image.Resampling.LANCZOS)

    image_array = np.asarray(padded_image, dtype=np.float32)
    image_array = image_array[..., [2, 1, 0]]

    if input_spec.layout == "NCHW":
        image_array = np.transpose(image_array, (2, 0, 1))

    return np.expand_dims(image_array, axis=0)


def process_predictions(preds: np.ndarray, tag_data: LabelData, general_threshold: float, character_threshold: float, remove_underscores: bool, tags_ignored: list[str], disable_character_threshold: bool) -> list[str]:
    scores = to_probabilities(preds)
    max_index = len(scores) - 1

    valid_general = [i for i in tag_data.general if 0 <= i <= max_index]
    valid_character = [i for i in tag_data.character if 0 <= i <= max_index]

    character_tags = [tag_data.names[i] for i in valid_character if scores[i] >= character_threshold] if not disable_character_threshold else []
    general_tags = [tag_data.names[i] for i in valid_general if scores[i] >= general_threshold]

    final_tags = general_tags + character_tags
    final_tags = [str(tag).strip() for tag in final_tags if str(tag).strip()]

    if remove_underscores:
        final_tags = [tag.replace("_", " ") for tag in final_tags]

    if tags_ignored:
        ignored_set = set(tag.lower().strip() for tag in tags_ignored)
        final_tags = [tag for tag in final_tags if tag.lower() not in ignored_set]

    return final_tags


def to_probabilities(preds: np.ndarray) -> np.ndarray:
    scores = preds.flatten().astype(np.float32)

    if np.all(scores >= 0.0) and np.all(scores <= 1.0):
        return scores

    return 1.0 / (1.0 + np.exp(-scores))


def unload_model(model: ort.InferenceSession):
    if model:
        del model
        gc.collect()

import json
import os
import random
import string

import numpy as np
from PIL import Image

import folder_paths
from comfy.cli_args import args


class SaveImageWebP:
    @staticmethod
    def _next_webp_counter(full_output_folder, filename_prefix, fallback_counter):
        try:
            entries = os.listdir(full_output_folder)
        except FileNotFoundError:
            return fallback_counter

        max_counter = -1
        for entry in entries:
            if not entry.startswith(filename_prefix) or not entry.endswith(".webp"):
                continue
            name_no_ext = entry[: -len(".webp")]
            underscore_index = name_no_ext.rfind("_")
            if underscore_index == -1:
                continue
            counter_str = name_no_ext[underscore_index + 1 :]
            if counter_str.isdigit():
                max_counter = max(max_counter, int(counter_str))

        if max_counter >= 0:
            return max(fallback_counter, max_counter + 1)

        return fallback_counter

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
                "quality": ("INT", {"default": 90, "min": 1, "max": 100, "step": 1}),
                "lossless": ("BOOLEAN", {"default": False}),
                "compression": (["slow", "normal", "fast"], {"default": "normal"}),
                "embed_workflow": ("BOOLEAN", {"default": True}),
                "save": ("BOOLEAN", {"default": True}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "image/save"

    def save_images(
        self,
        images,
        filename_prefix="ComfyUI",
        quality=90,
        lossless=False,
        compression="normal",
        embed_workflow=True,
        save=True,
        prompt=None,
        extra_pnginfo=None,
    ):
        if save:
            output_dir = folder_paths.get_output_directory()
            output_type = "output"
            resolved_prefix = filename_prefix
        else:
            output_dir = folder_paths.get_temp_directory()
            output_type = "temp"
            random_suffix = "".join(
                random.choice(string.ascii_lowercase) for _ in range(5)
            )
            resolved_prefix = f"webp_temp_{random_suffix}"
        ui_results = []

        exif_bytes = None
        if embed_workflow and not args.disable_metadata:
            exif = Image.Exif()
            if prompt is not None:
                exif[0x0110] = "prompt:{}".format(json.dumps(prompt))
            if extra_pnginfo is not None:
                initial_exif = 0x010F
                for key in extra_pnginfo:
                    exif[initial_exif] = "{}:{}".format(
                        key, json.dumps(extra_pnginfo[key])
                    )
                    initial_exif -= 1

            if len(exif) > 0:
                exif_bytes = exif.tobytes()

        for batch_number, image in enumerate(images):
            image_np = np.clip(image.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            pil_image = Image.fromarray(image_np)

            full_output_folder, filename, counter, subfolder, _ = (
                folder_paths.get_save_image_path(
                    resolved_prefix, output_dir, pil_image.width, pil_image.height
                )
            )

            filename_with_batch_num = filename.replace("%batch_num%", str(batch_number))
            counter = self._next_webp_counter(
                full_output_folder, resolved_prefix, counter
            )
            file_name = f"{filename_with_batch_num}_{counter:05}.webp"
            file_path = os.path.join(full_output_folder, file_name)

            method = {"slow": 6, "normal": 4, "fast": 2}.get(compression, 4)
            save_kwargs = {
                "format": "WEBP",
                "quality": int(quality),
                "lossless": bool(lossless),
                "method": method,
            }
            if exif_bytes:
                save_kwargs["exif"] = exif_bytes

            pil_image.save(file_path, **save_kwargs)

            ui_results.append(
                {"filename": file_name, "subfolder": subfolder, "type": output_type}
            )
            counter += 1

        return {"ui": {"images": ui_results}}

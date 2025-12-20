# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
vLLM implementation of ShieldGemma2 for image classification.

ShieldGemma2 is a safety classifier model that checks images against
predefined policies and returns Yes/No probabilities for policy violations.
"""
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal

import torch
from torch import nn
from transformers import BatchFeature

from vllm.config import VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalDataDict,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import ImageProcessorItems, ImageSize, MultiModalDataItems
from vllm.multimodal.processing import (
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.multimodal.profiling import BaseDummyInputsBuilder
from vllm.sequence import IntermediateTensors
from vllm.utils.tensor_schema import TensorSchema, TensorShape

from .interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    SupportsPP,
)
from .siglip import SiglipVisionModel
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)

logger = init_logger(__name__)

# Try to import ShieldGemma2Config from transformers
try:
    from transformers import ShieldGemma2Config, ShieldGemma2Processor
except ImportError:
    ShieldGemma2Config = None
    ShieldGemma2Processor = None
    logger.warning(
        "ShieldGemma2Config not found in transformers. "
        "Please upgrade transformers to use ShieldGemma2."
    )


class ShieldGemma2ImagePixelInputs(TensorSchema):
    """
    Dimensions:
        - bn: Batch size * number of images
        - c: Number of channels (3)
        - h: Height
        - w: Width
    """

    type: Literal["pixel_values"] = "pixel_values"
    data: Annotated[torch.Tensor, TensorShape("bn", 3, "h", "w")]


ShieldGemma2ImageInputs = ShieldGemma2ImagePixelInputs


class ShieldGemma2ProcessingInfo(BaseProcessingInfo):

    def get_hf_config(self):
        return self.ctx.get_hf_config(ShieldGemma2Config)

    def get_hf_processor(self, **kwargs: object):
        return self.ctx.get_hf_processor(ShieldGemma2Processor, **kwargs)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        # ShieldGemma2 supports one image at a time per policy
        return {"image": 1}

    def get_num_image_tokens(
        self,
        *,
        image_width: int,
        image_height: int,
        processor: Any | None = None,
    ) -> int:
        if processor is None:
            processor = self.get_hf_processor()

        # ShieldGemma2 uses mm_tokens_per_image (256 by default)
        return processor.image_seq_length

    def get_image_size_with_most_features(self) -> ImageSize:
        vision_config = self.get_hf_config().vision_config
        native_size = vision_config.image_size
        return ImageSize(height=native_size, width=native_size)

    def get_image_repl(
        self,
        *,
        image_width: int,
        image_height: int,
        processor: Any | None = None,
    ) -> PromptUpdateDetails[str]:
        if processor is None:
            processor = self.get_hf_processor()

        boi_token = processor.boi_token
        # ShieldGemma2 uses a simple image sequence without pan-and-scan
        image_text = boi_token

        repl_full = image_text.replace(boi_token, processor.full_image_sequence)

        tokenizer = processor.tokenizer
        vocab = tokenizer.get_vocab()
        image_token_id = vocab[tokenizer.image_token]

        return PromptUpdateDetails.select_token_id(repl_full, image_token_id)


class ShieldGemma2DummyInputsBuilder(
    BaseDummyInputsBuilder[ShieldGemma2ProcessingInfo]
):

    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_images = mm_counts.get("image", 0)
        processor = self.info.get_hf_processor()
        image_token = processor.boi_token
        return image_token * num_images

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions] | None = None,
    ) -> MultiModalDataDict:
        num_images = mm_counts.get("image", 0)
        target_width, target_height = self.info.get_image_size_with_most_features()

        image_overrides = mm_options.get("image") if mm_options else None

        return {
            "image": self._get_dummy_images(
                width=target_width,
                height=target_height,
                num_images=num_images,
                overrides=image_overrides,
            )
        }


class ShieldGemma2MultiModalProcessor(
    BaseMultiModalProcessor[ShieldGemma2ProcessingInfo]
):

    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        # ShieldGemma2Processor requires images - handle text-only case
        # (used during profiling/dummy input generation)
        tokenizer = self.info.get_tokenizer()
        if not mm_data:
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            return BatchFeature(dict(input_ids=[prompt_ids]), tensor_type="pt")

        processed_outputs = super()._call_hf_processor(
            prompt,
            mm_data,
            mm_kwargs,
            tok_kwargs,
        )

        # Ensure input_ids is 2D (batched) - ShieldGemma2Processor returns 1D
        if "input_ids" in processed_outputs:
            input_ids = processed_outputs["input_ids"]
            if input_ids.dim() == 1:
                processed_outputs["input_ids"] = input_ids.unsqueeze(0)

        return processed_outputs

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return dict(pixel_values=MultiModalFieldConfig.batched("image"))

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        hf_processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        image_token = hf_processor.boi_token

        def get_replacement_shieldgemma2(item_idx: int):
            images = mm_items.get_items("image", ImageProcessorItems)
            image_size = images.get_image_size(item_idx)
            return self.info.get_image_repl(
                image_width=image_size.width,
                image_height=image_size.height,
                processor=hf_processor,
            )

        return [
            PromptReplacement(
                modality="image",
                target=image_token,
                replacement=get_replacement_shieldgemma2,
            )
        ]


class ShieldGemma2MultiModalProjector(nn.Module):
    """
    Multi-modal projector for ShieldGemma2.
    Projects vision features to the language model's hidden size.
    Similar to PaliGemma's simple linear projection.
    """

    def __init__(self, vision_hidden_size: int, projection_dim: int):
        super().__init__()
        self.linear = nn.Linear(vision_hidden_size, projection_dim, bias=True)

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        hidden_states = self.linear(image_features)
        return hidden_states


@MULTIMODAL_REGISTRY.register_processor(
    ShieldGemma2MultiModalProcessor,
    info=ShieldGemma2ProcessingInfo,
    dummy_inputs=ShieldGemma2DummyInputsBuilder,
)
class ShieldGemma2ForImageClassification(nn.Module, SupportsMultiModal, SupportsPP):
    """
    ShieldGemma2 model for image classification (safety filtering).

    This model takes an image and a policy prompt as input and outputs
    Yes/No probabilities for policy violations.

    Usage:
        Use llm.generate() with the policy prompt and image.
        The model will output "Yes" or "No" token.
        Use logprobs to get the probabilities for classification.
    """

    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            # mapping for checkpoint names
            "model.language_model.": "language_model.model.",
            "model.vision_tower.": "vision_tower.",
            "model.multi_modal_projector.": "multi_modal_projector.",
            "lm_head.": "language_model.lm_head.",
        }
    )

    # Default Yes/No token indices (can be overridden by config)
    DEFAULT_YES_TOKEN_INDEX = 10784
    DEFAULT_NO_TOKEN_INDEX = 3771

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<start_of_image>"
        raise ValueError("Only image modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.config = config
        self.quant_config = quant_config
        self.multimodal_config = multimodal_config

        # Yes/No token indices for classification
        self.yes_token_index = getattr(
            config, "yes_token_index", self.DEFAULT_YES_TOKEN_INDEX
        )
        self.no_token_index = getattr(
            config, "no_token_index", self.DEFAULT_NO_TOKEN_INDEX
        )

        # Vision tower using SigLIP
        self.vision_tower = SiglipVisionModel(
            config.vision_config,
            quant_config,
            prefix=maybe_prefix(prefix, "vision_tower"),
        )

        # Multi-modal projector (simple linear like PaliGemma)
        self.multi_modal_projector = ShieldGemma2MultiModalProjector(
            vision_hidden_size=config.vision_config.hidden_size,
            projection_dim=config.text_config.hidden_size,
        )

        # Language model (Gemma3-based)
        self.language_model = init_vllm_registered_model(
            vllm_config=vllm_config,
            hf_config=config.text_config,
            prefix=maybe_prefix(prefix, "language_model"),
            architectures=["Gemma3ForCausalLM"],
        )

        # Apply logit scale if present
        logit_scale = getattr(config, "logit_scale", 1.0)
        if hasattr(self.language_model, "logits_processor"):
            self.language_model.logits_processor.scale *= logit_scale

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> ShieldGemma2ImageInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        image_embeds = kwargs.pop("image_embeds", None)

        if pixel_values is None and image_embeds is None:
            return None

        if pixel_values is not None:
            h = w = self.config.vision_config.image_size

            return ShieldGemma2ImagePixelInputs(
                type="pixel_values",
                data=pixel_values,
                resolve_bindings={"h": h, "w": w},
            )

        raise AssertionError("image_embeds not supported for ShieldGemma2")

    def _image_pixels_to_features(
        self,
        vision_tower: SiglipVisionModel,
        pixel_values: torch.Tensor,
    ) -> torch.Tensor:
        target_dtype = vision_tower.get_input_embeddings().weight.dtype
        image_features = vision_tower(pixel_values.to(dtype=target_dtype))
        return image_features

    def _process_image_input(
        self,
        image_input: ShieldGemma2ImageInputs,
    ) -> torch.Tensor:
        assert self.vision_tower is not None
        pixel_values = image_input["data"]
        image_features = self._image_pixels_to_features(
            self.vision_tower,
            pixel_values,
        )
        return self.multi_modal_projector(image_features)

    def get_language_model(self) -> torch.nn.Module:
        return self.language_model

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is None:
            return []
        vision_embeddings = self._process_image_input(image_input)
        # Scale embeddings like PaliGemma
        hidden_size = self.config.text_config.hidden_size
        vision_embeddings = vision_embeddings * (hidden_size**-0.5)
        return vision_embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None

        hidden_states = self.language_model.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

"""ModelFactory registry for pluggable video behavior model architectures."""

from __future__ import annotations

from typing import Any, Callable

from core.config import ModelConfig
from core.exceptions import ModelError
from models.base import BaseVideoModel


class ModelFactory:
    """Registry-based factory allowing new video architectures via configuration."""

    _registry: dict[str, type[BaseVideoModel]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[type[BaseVideoModel]], type[BaseVideoModel]]:
        key = name.strip().lower()

        def decorator(model_cls: type[BaseVideoModel]) -> type[BaseVideoModel]:
            if not issubclass(model_cls, BaseVideoModel):
                raise ModelError(
                    f"Registered model class '{model_cls.__name__}' must inherit from BaseVideoModel."
                )
            cls._registry[key] = model_cls
            return model_cls

        return decorator

    @classmethod
    def available_models(cls) -> list[str]:
        return sorted(cls._registry.keys())

    @classmethod
    def create(
        cls,
        architecture: str,
        num_classes: int,
        pretrained: bool = True,
        model_version: str = "1.0.0",
        **kwargs: Any,
    ) -> BaseVideoModel:
        key = architecture.strip().lower()
        if key not in cls._registry:
            raise ModelError(
                f"Unknown model architecture '{architecture}'. "
                f"Registered architectures: {cls.available_models()}"
            )
        model_cls = cls._registry[key]
        return model_cls(
            num_classes=num_classes,
            pretrained=pretrained,
            model_version=model_version,
            **kwargs,
        )

    @classmethod
    def create_from_config(
        cls,
        model_config: ModelConfig,
        num_classes: int,
        force_no_pretrained: bool = False,
    ) -> BaseVideoModel:
        """Instantiate model from ModelConfig and apply freeze/unfreeze fine-tuning policy."""
        use_pretrained = False if force_no_pretrained else bool(model_config.pretrained)
        model = cls.create(
            architecture=model_config.architecture,
            num_classes=num_classes,
            pretrained=use_pretrained,
            model_version=model_config.version,
            dropout=model_config.dropout,
        )

        if model_config.freeze_backbone:
            model.freeze_backbone()
            if model_config.unfreeze_layers:
                model.unfreeze_layers(model_config.unfreeze_layers)
        elif model_config.unfreeze_layers:
            model.freeze_backbone()
            model.unfreeze_layers(model_config.unfreeze_layers)
        else:
            model.unfreeze_backbone()

        return model

"""Core extraction, material, geometry, and Blender build package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .pipeline_orchestrator import (
    ExtractionRequest,
    ExtractionResult,
    PipelineOrchestrator,
)

__all__ = [
    "ExtractionRequest",
    "ExtractionResult",
    "PipelineOrchestrator",
    "PakEntry",
    "PakArchive",
    "PakRepository",
    "AttachmentSpec",
    "ResolvedAssetPlan",
    "AssetResolver",
    "ProcessedMaterialSpec",
    "TexturePipelineResult",
    "TexturePipeline",
    "ConvertedPart",
    "RecoilClipSpec",
    "DoorBoneTrack",
    "DoorAnimationClip",
    "GeometryConvertResult",
    "GeometryConverter",
    "ArmorMeshSpec",
    "ArmorExtractionResult",
    "ArmorPhysicsExtractor",
    "WreckManifest",
    "WreckPipeline",
    "BlenderBuildResult",
    "BlenderBuilder",
    "PreviewResult",
    "PreviewBuilder",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "PakEntry": (".pak_reader", "PakEntry"),
    "PakArchive": (".pak_reader", "PakArchive"),
    "PakRepository": (".pak_reader", "PakRepository"),
    "AttachmentSpec": (".asset_resolver", "AttachmentSpec"),
    "ResolvedAssetPlan": (".asset_resolver", "ResolvedAssetPlan"),
    "AssetResolver": (".asset_resolver", "AssetResolver"),
    "ProcessedMaterialSpec": (".texture_pipeline", "ProcessedMaterialSpec"),
    "TexturePipelineResult": (".texture_pipeline", "TexturePipelineResult"),
    "TexturePipeline": (".texture_pipeline", "TexturePipeline"),
    "ConvertedPart": (".geometry_converter", "ConvertedPart"),
    "RecoilClipSpec": (".geometry_converter", "RecoilClipSpec"),
    "DoorBoneTrack": (".geometry_converter", "DoorBoneTrack"),
    "DoorAnimationClip": (".geometry_converter", "DoorAnimationClip"),
    "GeometryConvertResult": (".geometry_converter", "GeometryConvertResult"),
    "GeometryConverter": (".geometry_converter", "GeometryConverter"),
    "ArmorMeshSpec": (".armor_physics", "ArmorMeshSpec"),
    "ArmorExtractionResult": (".armor_physics", "ArmorExtractionResult"),
    "ArmorPhysicsExtractor": (".armor_physics", "ArmorPhysicsExtractor"),
    "WreckManifest": (".wreck_pipeline", "WreckManifest"),
    "WreckPipeline": (".wreck_pipeline", "WreckPipeline"),
    "BlenderBuildResult": (".blender_builder", "BlenderBuildResult"),
    "BlenderBuilder": (".blender_builder", "BlenderBuilder"),
    "PreviewResult": (".preview_builder", "PreviewResult"),
    "PreviewBuilder": (".preview_builder", "PreviewBuilder"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    mod = import_module(module_name, package=__name__)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value

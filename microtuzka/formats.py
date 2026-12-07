from __future__ import annotations

from .pagexml import build_page_xml


def plain_text(result: dict) -> str:
    return result["text"]


def page_xml(result: dict) -> str:
    meta = result.get("meta") or {}
    return build_page_xml(
        result["page_id"], result["height"], result["width"], result["blocks"],
        software_name=meta.get("recognizer"), layout_name=meta.get("detector"),
        source_file=result["page_id"], language=meta.get("language"))


def formatted_result(result: dict, selected_format: str):
    if selected_format == "alto":
        return result["alto"]
    if selected_format == "txt":
        return plain_text(result)
    if selected_format == "page":
        return page_xml(result)
    raise ValueError(f"unsupported output format {selected_format!r}")

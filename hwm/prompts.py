from __future__ import annotations

from string import Formatter


def format_text_prompt(
    example,
    template,
    *,
    camera_names=(),
    normalize_fields=False,
    camera_aliases=None,
    optional_fields=None,
    optional_separator=" ",
):
    """Format required fields, then append available labeled text sections.

    ``optional_fields`` maps section labels to ordered sample-key fallbacks.
    Camera aliases change text only; input view order and image keys are preserved.
    Recipes without these options retain strict template-field validation.
    """
    fields = {name for _, name, _, _ in Formatter().parse(template) if name is not None}
    values = {}
    for name in fields:
        if not name.isidentifier():
            raise ValueError(f"Text template fields must be simple names, got {name!r}")
        value = example.get(name)
        if name == "cameras":
            names = example.get("cam_names", camera_names)
            if camera_aliases is not None:
                # An explicit mapping must cover the sample, rather than leaking raw keys.
                missing = [camera for camera in names if camera not in camera_aliases]
                if missing:
                    raise ValueError(f"Missing text camera aliases for {missing}")
                value = ", ".join(camera_aliases[camera] for camera in names)
            else:
                value = ", ".join(
                    camera.replace("_", " ").removesuffix(" camera") + " camera"
                    for camera in names
                )
        if (
            not isinstance(value, str)
            or not value.strip()
            or value.strip().lower() in {"none", "none."}
        ):
            raise ValueError(f"Text template requires non-empty {name}")
        if normalize_fields:
            value = " ".join(value.strip().rstrip(". ").split())
        values[name] = value
    sections = [template.format_map(values)]
    for label, keys in (optional_fields or {}).items():
        for key in [keys] if isinstance(keys, str) else keys:
            value = example.get(key)
            # Do not turn missing cells, IDs, lists or NaN into language supervision.
            if not isinstance(value, str):
                continue
            value = value.strip().rstrip(". ")
            if not value or value.lower() in {"none", "null", "nan", "n/a"}:
                continue
            if normalize_fields:
                value = " ".join(value.split())
            sections.append(f"{label}: {value}.")
            break
    return optional_separator.join(sections)


def format_chat_condition(example, text, *, negative=False):
    """Render configured roles using the same field rules as plain text prompts."""
    if negative:
        text = {**text, **(text.get("negative") or {})}
    example = {**text.get("field_defaults", {}), **example}
    options = dict(
        camera_names=text.get("camera_names", []),
        normalize_fields=text.get("normalize_prompt_fields", False),
        camera_aliases=text.get("camera_aliases"),
    )

    def render(template, fields=None):
        return (
            None
            if template is None
            else format_text_prompt(
                example,
                template,
                optional_fields=fields,
                optional_separator=text.get("optional_separator", " "),
                **options,
            )
        )

    user_template = text.get("user_prompt_template")
    if user_template is None:
        user_template = text.get("prompt_template", "{lang}")
    system = text.get("system_prompt")
    if text.get("system_prompt_template") is not None:
        system = render(text["system_prompt_template"])
    return {
        "system": system,
        "user": render(user_template, text.get("optional_fields")),
        "assistant": render(
            text.get("assistant_prompt_template"), text.get("assistant_optional_fields")
        ),
    }

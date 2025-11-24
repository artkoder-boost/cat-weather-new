"""Extract GPS coordinates and datetime from photo captions using GPT-4o."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from openai_client import OpenAIClient

# JSON schema for extracting GPS and datetime from caption
CAPTION_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "caption_gps_datetime_extraction_v1",
    "additionalProperties": False,
    "properties": {
        "latitude": {"type": ["number", "null"]},
        "longitude": {"type": ["number", "null"]},
        "datetime": {"type": ["string", "null"]},
        "confidence": {"type": ["string", "null"]},
    },
}

CAPTION_EXTRACTION_SYSTEM_PROMPT = """Ты ассистент проекта Котопогода. Твоя задача — извлечь из текста подписи к фотографии GPS-координаты (широту и долготу) и дату/время съёмки.

Верни JSON строго по схеме caption_gps_datetime_extraction_v1:
- latitude: число (широта в десятичных градусах, диапазон -90 до 90) или null
- longitude: число (долгота в десятичных градусах, диапазон -180 до 180) или null  
- datetime: строка в формате ISO 8601 (например "2024-01-15T14:30:00" или "2024-01-15T14:30:00+02:00") или null
- confidence: строка "high", "medium", "low" или null

Правила:
- Извлекай только явно указанные координаты и дату/время
- Координаты могут быть в формате: "54.7104, 20.5102", "54.7104°N 20.5102°E", "широта 54.7104, долгота 20.5102" и т.д.
- Дата может быть в формате: "15.01.2024 14:30", "2024-01-15 14:30", "15 января 2024 14:30" и т.д.
- Если координаты или дата/время не найдены или неоднозначны, возвращай null
- Оценивай confidence на основе однозначности данных в тексте"""

CAPTION_EXTRACTION_USER_PROMPT = """Проанализируй текст подписи к фотографии и извлеки GPS-координаты и дату/время съёмки, если они указаны.

Текст подписи:
{caption}

Верни результат в формате JSON."""


async def extract_gps_datetime_from_caption(
    caption: str,
    *,
    openai_client: OpenAIClient | None,
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """
    Extract GPS coordinates and datetime from photo caption using GPT-4o.

    Args:
        caption: The caption text from Telegram message
        openai_client: OpenAI client instance
        model: Model to use for extraction (default: gpt-4o-mini)

    Returns:
        Dictionary with extracted data:
        {
            "latitude": float or None,
            "longitude": float or None,
            "datetime": str or None (ISO format),
            "confidence": str or None ("high", "medium", "low")
        }
    """
    if not caption or not caption.strip():
        logging.debug("Caption extraction skipped: empty caption")
        return {
            "latitude": None,
            "longitude": None,
            "datetime": None,
            "confidence": None,
        }

    if not openai_client:
        logging.warning("Caption extraction skipped: OpenAI client not available")
        return {
            "latitude": None,
            "longitude": None,
            "datetime": None,
            "confidence": None,
        }

    caption_text = caption.strip()
    if len(caption_text) > 2000:
        logging.warning(
            "Caption extraction: caption too long (%d chars), truncating", len(caption_text)
        )
        caption_text = caption_text[:2000]

    user_prompt = CAPTION_EXTRACTION_USER_PROMPT.format(caption=caption_text)

    try:
        logging.info(
            "Extracting GPS/datetime from caption using %s (caption_len=%d)",
            model,
            len(caption_text),
        )

        response = await openai_client.generate_json(
            model=model,
            system_prompt=CAPTION_EXTRACTION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=CAPTION_EXTRACTION_SCHEMA,
            schema_name="caption_gps_datetime_extraction_v1",
        )

        if not response or not isinstance(response.content, dict):
            logging.warning("Caption extraction: invalid response from OpenAI")
            return {
                "latitude": None,
                "longitude": None,
                "datetime": None,
                "confidence": None,
            }

        result = response.content
        latitude = result.get("latitude")
        longitude = result.get("longitude")
        datetime_str = result.get("datetime")
        confidence = result.get("confidence")

        # Validate latitude/longitude ranges
        if latitude is not None:
            try:
                lat_float = float(latitude)
                if not (-90 <= lat_float <= 90):
                    logging.warning("Caption extraction: invalid latitude %s, ignoring", latitude)
                    latitude = None
                else:
                    latitude = lat_float
            except (TypeError, ValueError):
                logging.warning("Caption extraction: could not parse latitude %s", latitude)
                latitude = None

        if longitude is not None:
            try:
                lon_float = float(longitude)
                if not (-180 <= lon_float <= 180):
                    logging.warning("Caption extraction: invalid longitude %s, ignoring", longitude)
                    longitude = None
                else:
                    longitude = lon_float
            except (TypeError, ValueError):
                logging.warning("Caption extraction: could not parse longitude %s", longitude)
                longitude = None

        # Validate datetime format
        if datetime_str is not None and isinstance(datetime_str, str):
            datetime_str = datetime_str.strip()
            if not datetime_str:
                datetime_str = None
            else:
                # Try to parse to validate
                try:
                    # Try ISO format first
                    datetime.fromisoformat(datetime_str.replace("Z", "+00:00"))
                except ValueError:
                    logging.warning("Caption extraction: invalid datetime format %s", datetime_str)
                    datetime_str = None

        extracted = {
            "latitude": latitude,
            "longitude": longitude,
            "datetime": datetime_str,
            "confidence": confidence if isinstance(confidence, str) else None,
        }

        logging.info(
            "Caption extraction result: lat=%s lon=%s datetime=%s confidence=%s tokens=%s",
            latitude,
            longitude,
            datetime_str,
            confidence,
            response.total_tokens,
        )

        return extracted

    except Exception:
        logging.exception("Caption extraction failed")
        return {
            "latitude": None,
            "longitude": None,
            "datetime": None,
            "confidence": None,
        }

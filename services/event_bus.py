"""Pluggable Event Bus & Message Queue publishers for ASP.NET Core / Angular / Broker integration."""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Any

from core.logging import get_logger
from utils.privacy import redact_text_credentials

logger = get_logger(__name__)


class EventPublisher(ABC):
    """Abstract event sink (in-memory pub/sub, file queue, webhook, Kafka/RabbitMQ bridge)."""

    @abstractmethod
    def publish(self, event: dict[str, Any]) -> None:
        """Publish a confirmed behavior alert payload."""

    def close(self) -> None:
        """Cleanly flush and release publisher resources."""


class InMemoryEventBus(EventPublisher):
    """Thread-safe in-memory event bus with history buffer, sync queues (gRPC), and async queues (WebSocket)."""

    def __init__(self, max_history: int = 500) -> None:
        self._lock = threading.Lock()
        self._history: deque[dict[str, Any]] = deque(maxlen=max(10, int(max_history)))
        self._sync_subscribers: list[queue.Queue[dict[str, Any]]] = []
        self._async_subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []

    def publish(self, event: dict[str, Any]) -> None:
        payload = _sanitize_event_payload(event)
        with self._lock:
            self._history.append(payload)
            sync_subs = list(self._sync_subscribers)
            async_subs = list(self._async_subscribers)

        for q in sync_subs:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    pass

        for loop, aq in async_subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(_safe_async_put, aq, payload)

    def recent_events(
        self,
        limit: int = 50,
        camera_id: str | None = None,
        label: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._history)
        if camera_id is not None:
            items = [e for e in items if e.get("camera_id") == camera_id]
        if label is not None:
            items = [e for e in items if str(e.get("label", "")).lower() == label.lower()]
        return items[-max(1, int(limit)) :]

    def clear(self) -> int:
        with self._lock:
            cleared = len(self._history)
            self._history.clear()
        return cleared

    def subscribe_sync(self, maxsize: int = 100) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=maxsize)
        with self._lock:
            self._sync_subscribers.append(q)
        return q

    def unsubscribe_sync(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._sync_subscribers:
                self._sync_subscribers.remove(q)

    def subscribe_async(
        self,
        loop: asyncio.AbstractEventLoop,
        maxsize: int = 100,
    ) -> asyncio.Queue[dict[str, Any]]:
        aq: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._async_subscribers.append((loop, aq))
        return aq

    def unsubscribe_async(self, aq: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._async_subscribers = [(lp, q) for lp, q in self._async_subscribers if q is not aq]


class FileJSONLQueuePublisher(EventPublisher):
    """Durable append-only JSONL event queue suitable for log shippers or offline replay."""

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def publish(self, event: dict[str, Any]) -> None:
        payload = _sanitize_event_payload(event)
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._lock:
            with self.file_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()

    def clear(self) -> None:
        with self._lock:
            if self.file_path.exists():
                self.file_path.unlink()


class WebhookEventPublisher(EventPublisher):
    """Non-blocking HTTP webhook publisher to push events to backend or broker gateways."""

    def __init__(
        self,
        webhook_url: str | None = None,
        timeout_sec: float = 5.0,
        max_queue: int = 200,
        webhook_secret: str | None = None,
    ) -> None:
        self._config_lock = threading.Lock()
        self.webhook_url: str | None = str(webhook_url).strip() if webhook_url else None
        self.webhook_secret: str | None = str(webhook_secret).strip() if webhook_secret else None
        self.timeout_sec = float(timeout_sec)
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._worker = threading.Thread(
            target=self._dispatch_loop, name="WebhookPublisherThread", daemon=True
        )
        self._worker.start()

    def configure(self, webhook_url: str | None, webhook_secret: str | None = None) -> None:
        """Dynamically set or clear the target webhook URL and optional shared secret."""
        with self._config_lock:
            self.webhook_url = str(webhook_url).strip() if webhook_url else None
            if webhook_secret is not None:
                self.webhook_secret = str(webhook_secret).strip() or None

    def current_target(self) -> dict[str, Any]:
        with self._config_lock:
            return {
                "configured": bool(self.webhook_url),
                "webhook_url": self.webhook_url,
                "has_secret": bool(self.webhook_secret),
            }

    def publish(self, event: dict[str, Any]) -> None:
        with self._config_lock:
            if not self.webhook_url:
                return
        payload = _sanitize_event_payload(event)
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            logger.warning("Webhook event queue full; dropping oldest event.")
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(payload)
            except Exception:
                pass

    def _dispatch_loop(self) -> None:
        import httpx

        with httpx.Client(timeout=self.timeout_sec) as client:
            while not self._stop.is_set():
                try:
                    payload = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                with self._config_lock:
                    target_url = self.webhook_url
                    secret = self.webhook_secret
                if not target_url:
                    continue
                headers = {"X-AI-Webhook-Secret": secret} if secret else None
                try:
                    resp = client.post(target_url, json=payload, headers=headers)
                    if resp.status_code >= 400:
                        logger.warning(
                            "Webhook POST returned HTTP %d for event %s",
                            resp.status_code,
                            payload.get("event_id"),
                        )
                except Exception as exc:
                    logger.warning("Webhook publish error: %s", exc)

    def close(self) -> None:
        self._stop.set()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)


class CompositeEventPublisher(EventPublisher):
    """Fan-out publisher forwarding events to multiple sinks simultaneously."""

    def __init__(self, publishers: list[EventPublisher]) -> None:
        self.publishers = list(publishers)

    def publish(self, event: dict[str, Any]) -> None:
        for pub in self.publishers:
            try:
                pub.publish(event)
            except Exception as exc:
                logger.warning("Event sink '%s' failed: %s", type(pub).__name__, exc)

    def close(self) -> None:
        for pub in self.publishers:
            try:
                pub.close()
            except Exception:
                pass


def _safe_async_put(aq: asyncio.Queue[dict[str, Any]], payload: dict[str, Any]) -> None:
    try:
        aq.put_nowait(payload)
    except asyncio.QueueFull:
        try:
            aq.get_nowait()
            aq.put_nowait(payload)
        except Exception:
            pass


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text_credentials(value)
    if isinstance(value, dict):
        return {k: _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(v) for v in value]
    return value


def _sanitize_event_payload(event: dict[str, Any]) -> dict[str, Any]:
    return {k: _sanitize_value(v) for k, v in event.items()}

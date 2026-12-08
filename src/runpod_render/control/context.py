"""Process-wide dependencies shared by the API and the scheduler."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from runpod_render.contracts import Provider

from .db import make_engine, make_sessionmaker
from .modal_backend import ModalClient
from .runpod import RunPodClient
from .settings import Settings
from .storage import Storage


@dataclass
class Context:
    settings: Settings
    engine: Engine
    sessions: sessionmaker
    storage: Storage
    runpod: RunPodClient
    modal: ModalClient

    def client(self, provider: Provider | str) -> RunPodClient | ModalClient:
        """The job API client of a provider; both have RunPodClient's run/status/health/cancel."""
        return self.modal if Provider(provider) == Provider.MODAL else self.runpod

    @classmethod
    def build(cls, settings: Settings, *, engine: Engine | None = None, storage: Storage | None = None,
              runpod: RunPodClient | None = None, modal: ModalClient | None = None) -> Context:
        engine = engine or make_engine(settings.database_url)
        return cls(settings=settings, engine=engine, sessions=make_sessionmaker(engine),
                   storage=storage or Storage(settings),
                   runpod=runpod or RunPodClient(settings.runpod_api_base, settings.runpod_api_key,
                                                 timeout_s=settings.runpod_timeout_s),
                   modal=modal or ModalClient(settings.modal_app, environment=settings.modal_environment))

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, List

from llm.llm_router import LLMRouter


@dataclass
class LLMModelConfig:
    """
    1つの LLM モデルに関する設定情報。

    - name:       論理名（"gpt4o", "gpt51", "hermes" など）
    - vendor:     ベンダー種別（"openai", "openrouter" など）
    - router_fn:  LLMRouter 内で呼び出すメソッド名（文字列）
    - priority:   優先度（大きいほど優先）
    - enabled:    有効フラグ
    - extra:      APIキー名や model_family などの追加情報
    """
    name: str
    vendor: str
    router_fn: str
    priority: float = 1.0
    enabled: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)


class LLMManager:
    """
    LLM モデル群のメタ情報を管理するクラス。

    役割はあくまで「設定のレジストリ」であって、
    ここから直接 API 呼び出しは行わない……のだけれど、

    - 互換性のために MemoryAI などから使われる `call_model()` だけは
      ここに薄いラッパとして残しておく。

    実際の呼び出しは LLMRouter が行い、
    どのメソッドを呼ぶかは `router_fn` で決まる。
    """

    # persona_id ごとのシングルトン管理
    _POOL: Dict[str, "LLMManager"] = {}

    @classmethod
    def get_or_create(cls, persona_id: str = "default") -> "LLMManager":
        """
        persona_id ごとに LLMManager を 1 個だけ作って共有するヘルパ。

        - すでに作られていればそれを返す
        - なければ新規作成し、デフォルトモデルを登録してから保存する
        """
        if persona_id in cls._POOL:
            return cls._POOL[persona_id]

        # 新規作成
        manager = cls(persona_id=persona_id)

        # デフォルト構成（必要に応じて llm_default.yaml 読み込みなどを
        # この直前 or 直後に追加しても良い）
        manager.register_gpt4o(priority=3.0, enabled=True)
        manager.register_gpt51(priority=2.0, enabled=True)
        manager.register_hermes(priority=1.0, enabled=True)

        cls._POOL[persona_id] = manager
        return manager

    def __init__(self, persona_id: str = "default") -> None:
        # persona ごとなどに分けたい時用の識別子
        self.persona_id = persona_id
        # name -> LLMModelConfig
        self._models: Dict[str, LLMModelConfig] = {}
        # 互換性用：内部で使うルーター
        self._router = LLMRouter()

    # ==============================
    # モデル登録系
    # ==============================
    def register_model(
        self,
        name: str,
        *,
        vendor: str,
        router_fn: str,
        priority: float = 1.0,
        enabled: bool = True,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        汎用のモデル登録メソッド。
        """
        cfg = LLMModelConfig(
            name=name,
            vendor=vendor,
            router_fn=router_fn,
            priority=priority,
            enabled=enabled,
            extra=extra or {},
        )
        self._models[name] = cfg

    # --- 便利メソッド（標準3モデル） --------------------

    def register_gpt4o(self, *, priority: float = 3.0, enabled: bool = True) -> None:
        """
        gpt-4o 系のモデルを登録するためのヘルパ。
        実際の呼び出しは LLMRouter.call_gpt4o() を使う前提。
        """
        self.register_model(
            "gpt4o",
            vendor="openai",
            router_fn="call_gpt4o",
            priority=priority,
            enabled=enabled,
            extra={
                "env_key": "OPENAI_API_KEY",
                "model_family": "gpt-4o",
            },
        )

    def register_gpt51(self, *, priority: float = 2.0, enabled: bool = True) -> None:
        """
        gpt-5.1 系のモデルを登録するためのヘルパ。
        実際の呼び出しは LLMRouter.call_gpt51() を使う前提。
        """
        self.register_model(
            "gpt51",
            vendor="openai",
            router_fn="call_gpt51",
            priority=priority,
            enabled=enabled,
            extra={
                "env_key": "OPENAI_API_KEY",
                "model_family": "gpt-5.1",
            },
        )

    def register_hermes(self, *, priority: float = 1.0, enabled: bool = True) -> None:
        """
        Hermes 系（OpenRouter）のモデルを登録するためのヘルパ。
        実際の呼び出しは LLMRouter.call_hermes() を使う前提。
        """
        self.register_model(
            "hermes",
            vendor="openrouter",
            router_fn="call_hermes",
            priority=priority,
            enabled=enabled,
            extra={
                "env_key": "OPENROUTER_API_KEY",
                "model_family": "hermes",
            },
        )

    # ==============================
    # 取得系
    # ==============================
    def get_model_props(self) -> Dict[str, Dict[str, Any]]:
        """
        ModelsAI / View で使いやすいように dict 化した形で返す。
        """
        result: Dict[str, Dict[str, Any]] = {}
        for name, cfg in self._models.items():
            result[name] = {
                "vendor": cfg.vendor,
                "router_fn": cfg.router_fn,
                "priority": cfg.priority,
                "enabled": cfg.enabled,
                "extra": dict(cfg.extra),
            }
        return result

    def get_models_sorted(self) -> Dict[str, Dict[str, Any]]:
        """
        priority の高い順にソート済みの dict を返すヘルパ。
        """
        items = sorted(
            self._models.items(),
            key=lambda kv: kv[1].priority,
            reverse=True,
        )
        result: Dict[str, Dict[str, Any]] = {}
        for name, cfg in items:
            result[name] = {
                "vendor": cfg.vendor,
                "router_fn": cfg.router_fn,
                "priority": cfg.priority,
                "enabled": cfg.enabled,
                "extra": dict(cfg.extra),
            }
        return result

    # ==============================
    # 互換性用のラッパ: call_model
    # ==============================
    def call_model(
        self,
        model_name: str,
        messages: List[Dict[str, str]],
    ) -> Any:
        """
        旧仕様との互換性のための薄いラッパ。

        MemoryAI などがまだ `llm_manager.call_model("gpt51", messages)`
        のように呼んでくる想定なので、その呼び出しを受け止めて
        内部で LLMRouter の適切なメソッドへ振り分ける。

        戻り値は LLMRouter 側の戻り値をそのまま返す
        （通常は (reply_text, usage) のタプル or reply_text 文字列）。
        """
        cfg = self._models.get(model_name)
        if cfg is None:
            raise ValueError(f"unknown model: {model_name}")

        if not cfg.enabled:
            raise RuntimeError(f"model '{model_name}' is disabled")

        fn_name = cfg.router_fn
        fn = getattr(self._router, fn_name, None)
        if fn is None:
            raise RuntimeError(f"router has no function '{fn_name}'")

        # 実際の LLM 呼び出し
        return fn(messages)  # type: ignore[misc]

    # ==============================
    # YAML ロード（将来拡張用のダミー実装）
    # ==============================
    def load_default_config(self, path: Optional[str] = None) -> bool:
        """
        llm_default.yaml から設定を読み込むためのメソッド。
        いまは「ファイルがあれば読む / 無ければ False」を返す簡易版。
        """
        import os

        if path is None:
            path = "llm_default.yaml"

        if not os.path.exists(path):
            return False

        try:
            import yaml  # type: ignore[import]
        except Exception:
            # PyYAML が入っていなければ読み込みはスキップ
            return False

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except Exception:
            return False

        models = data.get("models")
        if not isinstance(models, dict):
            return False

        for name, cfg in models.items():
            if not isinstance(cfg, dict):
                continue
            vendor = str(cfg.get("vendor", ""))
            router_fn = str(cfg.get("router_fn", ""))
            if not vendor or not router_fn:
                continue

            priority_raw = cfg.get("priority", 1.0)
            try:
                priority = float(priority_raw)
            except Exception:
                priority = 1.0

            enabled = bool(cfg.get("enabled", True))
            extra = cfg.get("extra") or {}
            if not isinstance(extra, dict):
                extra = {}

            self.register_model(
                name,
                vendor=vendor,
                router_fn=router_fn,
                priority=priority,
                enabled=enabled,
                extra=extra,
            )

        return True

# actors/models_ai.py

from __future__ import annotations
from typing import Dict, Any, List

from llm.llm_router import LLMRouter
from llm.llm_manager import LLMManager


class ModelsAI:
    """
    複数の LLM モデルを束ねて呼び出すヘルパ。

    - AnswerTalker からは LLMManager インスタンスを受け取る
    - 毎回 collect() のたびに LLMManager.get_model_props() で
      最新のモデル定義を取得してループする
    """

    def __init__(self, llm_manager: LLMManager) -> None:
        self.router = LLMRouter()
        # ここでは「設定レジストリ」としての LLMManager を保持しておく
        self.llm_manager = llm_manager

    def _normalize_result(self, result: Any) -> Dict[str, Any]:
        reply_text = None
        usage = None
        meta: Dict[str, Any] = {}

        if isinstance(result, tuple):
            if len(result) >= 2:
                reply_text, usage = result[:2]
            elif len(result) == 1:
                reply_text = result[0]
        else:
            reply_text = result

        return {
            "text": (reply_text or ""),
            "usage": usage,
            "meta": meta,
        }

    def collect(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Persona.build_messages() で組み立てた messages を全モデルに投げ、
        それぞれの結果をまとめて返す。
        """
        results: Dict[str, Any] = {}

        # ★ ここで毎回、LLMManager からモデル定義を取得
        model_props = self.llm_manager.get_model_props()

        for name, props in model_props.items():
            enabled = props.get("enabled", True)
            if not enabled:
                results[name] = {
                    "status": "disabled",
                    "error": "disabled_by_config",
                }
                continue

            fn_name = props.get("router_fn")
            if not fn_name:
                results[name] = {
                    "status": "error",
                    "error": "router_fn not defined",
                }
                continue

            fn = getattr(self.router, fn_name, None)
            if fn is None:
                results[name] = {
                    "status": "error",
                    "error": f"router has no '{fn_name}'",
                }
                continue

            try:
                raw = fn(messages)  # type: ignore[misc]
                norm = self._normalize_result(raw)
                norm["status"] = "ok"
                results[name] = norm
            except Exception as e:
                results[name] = {
                    "status": "error",
                    "error": str(e),
                }

        return results

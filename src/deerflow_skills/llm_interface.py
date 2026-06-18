"""
LLM interface abstraction for DeerFlow skills.
Provides a unified interface for calling LLM backends (OpenAI, etc.)
with a smart rule-based fallback when no API key is configured.
"""

from __future__ import annotations
from deerflow_skills._load_env import *  # noqa

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Structured response from LLM."""
    content: str
    model: str = "rule-based"
    tokens_used: int = 0
    finish_reason: str = "stop"


class LLMInterface:
    """Unified LLM interface with automatic backend selection.

    Checks for API keys in order: OPENAI_API_KEY -> custom models.
    Falls back to smart rule-based analysis when no API is available.
    """

    _instance: Optional[LLMInterface] = None

    def __init__(self, model: str = "auto"):
        self.model = model
        self._openai_key = os.environ.get("OPENAI_API_KEY", "")
        self._available = bool(self._openai_key)

    @classmethod
    def get_instance(cls, model: str = "auto") -> LLMInterface:
        if cls._instance is None:
            cls._instance = cls(model)
        else:
            # Refresh API key from environment in case it was set after init
            new_key = os.environ.get("OPENAI_API_KEY", "")
            if new_key != cls._instance._openai_key:
                cls._instance._openai_key = new_key
                cls._instance._available = bool(new_key)
        return cls._instance

    @classmethod
    def reset_instance(cls):
        """Reset the singleton so next get_instance() creates a fresh one."""
        cls._instance = None

    @property
    def is_available(self) -> bool:
        """Check if any LLM provider is configured."""
        if self._available:
            return True
        url, key, model, provider = self._detect_provider()
        return key is not None

    def chat(self, system_prompt: str, user_prompt: str, **kwargs) -> LLMResponse:
        """Send a chat completion request.

        Uses OpenAI API if available, otherwise falls back to
        rule-based analysis.
        """
        if self.is_available:
            return self._call_openai(system_prompt, user_prompt, **kwargs)
        else:
            logger.info("No LLM API key found, using rule-based analysis")
            return self._rule_based_fallback(system_prompt, user_prompt, **kwargs)

    # Provider configs: (api_url, env_var, default_model)
    # These providers expose OpenAI-compatible chat-completions APIs.
    _PROVIDERS = {
        "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY", "gpt-4o-mini"),
        "deepseek": ("https://api.deepseek.com/v1/chat/completions", "DEEPSEEK_API_KEY", "deepseek-chat"),
        "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", "DASHSCOPE_API_KEY", "qwen-plus"),
        "zhipu": ("https://open.bigmodel.cn/api/paas/v4/chat/completions", "ZHIPU_API_KEY", "glm-4-flash"),
        "kimi": ("https://api.moonshot.cn/v1/chat/completions", "MOONSHOT_API_KEY", "moonshot-v1-8k"),
        "siliconflow": ("https://api.siliconflow.cn/v1/chat/completions", "SILICONFLOW_API_KEY", "Qwen/Qwen2.5-72B-Instruct"),
        "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", "openai/gpt-4o-mini"),
        "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "llama-3.1-8b-instant"),
        "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY", "gemini-1.5-flash"),
        "volcengine": ("https://ark.cn-beijing.volces.com/api/v3/chat/completions", "ARK_API_KEY", "doubao-1-5-lite-32k-250115"),
        "custom": ("", "LLM_API_KEY", "gpt-4o-mini"),
    }

    _PROVIDER_LABELS = {
        "openai": "OpenAI",
        "deepseek": "DeepSeek",
        "qwen": "通义千问 / DashScope",
        "zhipu": "智谱 GLM",
        "kimi": "Kimi / Moonshot",
        "siliconflow": "硅基流动 SiliconFlow",
        "openrouter": "OpenRouter",
        "groq": "Groq",
        "gemini": "Google Gemini(OpenAI兼容)",
        "volcengine": "火山方舟 / Doubao",
        "custom": "自定义 OpenAI-Compatible",
    }

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    @classmethod
    def provider_options(cls) -> list[dict[str, str]]:
        return [
            {
                "name": name,
                "label": cls._PROVIDER_LABELS.get(name, name),
                "base_url": url,
                "env_var": env_var,
                "model": model,
            }
            for name, (url, env_var, model) in cls._PROVIDERS.items()
        ]

    def _detect_provider(self) -> tuple:
        """Auto-detect available LLM provider from env vars."""
        custom_key = os.environ.get("LLM_API_KEY", "")
        custom_url = os.environ.get("LLM_BASE_URL", "")
        custom_model = os.environ.get("LLM_MODEL", "")
        if custom_key and custom_url:
            return (custom_url, custom_key, custom_model or self._PROVIDERS["custom"][2], "custom")

        preferred = os.environ.get("LLM_PROVIDER", "").strip().lower()
        if preferred in self._PROVIDERS:
            url, env_var, model = self._PROVIDERS[preferred]
            key = os.environ.get(env_var, "") or custom_key
            api_url = os.environ.get("LLM_BASE_URL", "") or url
            default_model = os.environ.get("LLM_MODEL", "") or model
            if key and api_url:
                return (api_url, key, default_model, preferred)

        for name, (url, env_var, model) in self._PROVIDERS.items():
            if name == "custom":
                continue
            key = os.environ.get(env_var, "")
            if key:
                return (os.environ.get("LLM_BASE_URL", "") or url, key, os.environ.get("LLM_MODEL", "") or model, name)
        return (None, None, None, None)

    def _call_openai(self, system_prompt: str, user_prompt: str, **kwargs) -> LLMResponse:
        """Call LLM API with multi-provider support."""
        try:
            from urllib.request import Request, urlopen
            import urllib.error

            api_url, api_key, default_model, provider = self._detect_provider()
            if not api_key:
                api_key = self._openai_key
                api_url = self._PROVIDERS["openai"][0]
                default_model = self._PROVIDERS["openai"][2]
                provider = "openai"

            model = kwargs.get("model", None)
            if model in (None, "auto", ""):
                model = default_model
            temperature = kwargs.get("temperature", 0.3)
            max_tokens = kwargs.get("max_tokens", 4096)

            import ssl
            ctx = ssl.create_default_context()
            timeout = int(float(kwargs.get("timeout", os.environ.get("LLM_TIMEOUT_SECONDS", 240))))
            retries = int(float(kwargs.get("retries", os.environ.get("LLM_RETRIES", 2))))
            last_error = None

            for attempt in range(retries + 1):
                payload = json.dumps({
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }).encode("utf-8")

                req = Request(
                    api_url,
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                    },
                )
                try:
                    with urlopen(req, timeout=timeout, context=ctx) as resp:
                        data = json.loads(resp.read())
                        choice = data["choices"][0]
                        return LLMResponse(
                            content=choice["message"]["content"],
                            model=f"{provider}/{data.get('model', model)}",
                            tokens_used=data.get("usage", {}).get("total_tokens", 0),
                            finish_reason=choice.get("finish_reason", "stop"),
                        )
                except Exception as retry_error:
                    last_error = retry_error
                    logger.warning(
                        f"LLM call failed ({provider}, attempt {attempt + 1}/{retries + 1}): {retry_error}"
                    )
                    if attempt >= retries:
                        raise
        except Exception as e:
            logger.warning(f"LLM call failed ({provider if 'provider' in dir() else '?'}): {e}, falling back to rule-based")
            return self._rule_based_fallback(system_prompt, user_prompt, **kwargs)

    def _rule_based_fallback(
        self, system_prompt: str, user_prompt: str, **kwargs
    ) -> LLMResponse:
        """Smart rule-based fallback analysis."""
        task_type = self._detect_task_type(system_prompt, user_prompt)
        content = ""

        if task_type == "paper_review":
            content = self._rule_paper_review(user_prompt)
        elif task_type == "algorithm_extraction":
            content = self._rule_algorithm_extraction(user_prompt)
        elif task_type == "deep_research":
            content = self._rule_deep_research(user_prompt)
        else:
            content = self._rule_generic(user_prompt)

        return LLMResponse(content=content, model="rule-based-v2")

    def _detect_task_type(self, system_prompt: str, user_prompt: str) -> str:
        combined = (system_prompt + " " + user_prompt).lower()
        if "review" in combined or "审阅" in combined or "evaluate paper" in combined:
            return "paper_review"
        if "algorithm" in combined or "extract" in combined or "pseudocode" in combined:
            return "algorithm_extraction"
        if "research" in combined or "literature" in combined or "survey" in combined:
            return "deep_research"
        return "generic"

    def _rule_paper_review(self, user_prompt: str) -> str:
        """Rule-based paper review with real text analysis."""
        import json

        lines = user_prompt.split("\n")
        text = user_prompt

        metrics = {
            "overall_score": 70,
            "technical_depth": 65,
            "experimental_quality": 68,
            "clarity": 72,
            "novelty": 60,
        }

        positive = [
            "convex optimization", "semidefinite programming", "Cramér-Rao",
            "NLOS", "robust", "weighted least squares", "l1-norm",
            "RSS", "TOA", "TDOA", "AOA", "anchor", "localization",
            "convergence", "closed-form", "complexity analysis",
            "MIMO", "beamforming", "mmWave", "channel estimation",
            "federated learning", "compressed sensing",
        ]
        concern = [
            "assume", "approximately", "ignoring", "simplified",
            "without loss of generality",
        ]

        pos_count = sum(1 for kw in positive if kw.lower() in text.lower())
        con_count = sum(1 for kw in concern if kw.lower() in text.lower())
        math_count = text.count("$") + text.count("\\frac") + text.count("\\sum")
        ref_count = text.lower().count("[ref") + text.lower().count("citation")
        total_chars = max(len(text), 1)

        metrics["technical_depth"] = min(95, 50 + pos_count * 4 + math_count * 0.5)
        metrics["experimental_quality"] = min(95, 55 + ref_count * 2 - con_count * 3)
        metrics["clarity"] = min(95, 60 + (total_chars / 500) * 2)
        metrics["novelty"] = min(95, 45 + pos_count * 3)

        weights = {"technical_depth": 0.30, "experimental_quality": 0.25, "clarity": 0.20, "novelty": 0.25}
        overall = sum(metrics[k] * weights[k] for k in weights)
        metrics["overall_score"] = round(min(95, max(30, overall)), 1)

        strengths = []
        weaknesses = []

        if pos_count >= 5:
            strengths.append(f"论文涉及{pos_count}个通信领域关键概念，技术覆盖较广")
        else:
            weaknesses.append("技术概念使用较少，建议增加更多技术细节和理论分析")

        if math_count > 10:
            strengths.append(f"包含{math_count:.0f}处数学表达式，理论推导较为充分")
        else:
            weaknesses.append("数学推导不够充分，建议补充更多的理论分析和公式推导")

        if ref_count > 5:
            strengths.append("参考文献引用充分，对相关工作有较好的调研")
        else:
            weaknesses.append("参考文献较少，建议扩展文献调研以覆盖更多现有工作")

        if con_count <= 2:
            strengths.append("论述较为严谨，较少使用模糊表达")
        else:
            weaknesses.append("存在较多假设和简化表述，建议增加论证的严谨性")

        if metrics["overall_score"] >= 70:
            recommendation = "Minor Revision"
        elif metrics["overall_score"] >= 50:
            recommendation = "Major Revision"
        else:
            recommendation = "Reject"

        detailed = f"""## 详细评审意见

### 技术深度分析
- 技术关键词命中: {pos_count} 个
- 数学表达式数: {math_count:.0f}
- 评分: {metrics['technical_depth']:.1f}/100

### 实验与验证
- 文献引用数(估计): {ref_count}
- 评分: {metrics['experimental_quality']:.1f}/100

### 写作质量
- 文本长度: {total_chars} 字符
- 评分: {metrics['clarity']:.1f}/100

### 创新性
- 关键概念密度: {pos_count/max(total_chars/1000, 1):.1f} per 1000 chars
- 评分: {metrics['novelty']:.1f}/100

### 总体建议
{recommendation}
"""

        result = {
            "scores": metrics,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "recommendation": recommendation,
            "detailed_comments": detailed,
        }
        return json.dumps(result, ensure_ascii=False, indent=2)

    def _rule_algorithm_extraction(self, user_prompt: str) -> str:
        """Rule-based algorithm extraction from paper text."""
        import json

        text = user_prompt
        algorithms = []

        algo_patterns = [
            (r"(?i)(?:weighted\s+)?least\s+squares?", "Weighted Least Squares (WLS)", "linear"),
            (r"(?i)semidefinite\s+program", "Semidefinite Programming (SDP)", "convex"),
            (r"(?i)maximum\s+likelihood", "Maximum Likelihood Estimation (MLE)", "statistical"),
            (r"(?i)(?:iterative\s+)?gradient\s+descent", "Gradient Descent", "iterative"),
            (r"(?i)gauss[\s-]*newton", "Gauss-Newton", "iterative"),
            (r"(?i)levenberg[\s-]*marquardt", "Levenberg-Marquardt", "iterative"),
            (r"(?i)kalman\s+filter", "Kalman Filter", "sequential"),
            (r"(?i)particle\s+filter", "Particle Filter", "sequential"),
            (r"(?i)l1[\s-]*norm", "l1-norm regularization", "sparse"),
            (r"(?i)LASSO", "LASSO", "sparse"),
            (r"(?i)compressed\s+sensing", "Compressed Sensing", "sparse"),
            (r"(?i)expectation[\s-]*maximization", "EM Algorithm", "statistical"),
            (r"(?i)belief\s+propagation", "Belief Propagation", "graphical"),
            (r"(?i)deep\s+(?:neural\s+)?network", "Deep Neural Network", "deep_learning"),
            (r"(?i)convolutional\s+neural", "CNN", "deep_learning"),
            (r"(?i)reinforcement\s+learning", "Reinforcement Learning", "deep_learning"),
            (r"(?i)federated\s+learning", "Federated Learning", "distributed"),
            (r"(?i)convex\s+optimization", "Convex Optimization", "convex"),
            (r"(?i)robust\s+wls", "Robust WLS", "robust"),
            (r"(?i)huber\s+(?:loss|function)", "Huber Robust Regression", "robust"),
        ]

        for pattern, name, category in algo_patterns:
            count = len(re.findall(pattern, text))
            if count > 0:
                algorithms.append({
                    "name": name,
                    "category": category,
                    "mentions": count,
                })

        algorithms.sort(key=lambda x: x["mentions"], reverse=True)

        top = algorithms[0] if algorithms else {"name": "Unknown", "category": "general"}

        result = {
            "primary_algorithm": top["name"],
            "primary_category": top.get("category", "general"),
            "all_algorithms": algorithms[:5],
            "total_detected": len(algorithms),
        }
        return json.dumps(result, ensure_ascii=False, indent=2)

    def _rule_deep_research(self, user_prompt: str) -> str:
        """Rule-based deep research analysis."""
        import json

        query = user_prompt
        topics = {
            "localization": ["WSN localization", "indoor positioning", "NLOS mitigation"],
            "MIMO": ["massive MIMO", "beamforming", "channel estimation"],
            "5G": ["5G NR", "mmWave", "network slicing"],
            "6G": ["RIS", "THz", "AI-native"],
            "AI": ["deep learning wireless", "federated learning", "reinforcement learning"],
        }

        detected = []
        for topic, subtopics in topics.items():
            for st in subtopics:
                if st.lower() in query.lower():
                    detected.append(topic)
                    break

        if not detected:
            detected = ["wireless communications"]

        result = {
            "detected_topics": detected,
            "related_fields": ["signal processing", "optimization", "machine learning"],
            "suggested_venues": [
                "IEEE Transactions on Wireless Communications",
                "IEEE Wireless Communications Letters",
                "IEEE Signal Processing Letters",
            ],
            "note": "For real-time paper search, set OPENAI_API_KEY or configure academic API access.",
        }
        return json.dumps(result, ensure_ascii=False, indent=2)

    def _rule_generic(self, user_prompt: str) -> str:
        import json
        return json.dumps({"analysis": "No specific analysis pattern matched."}, ensure_ascii=False)


def get_llm(model: str = "auto") -> LLMInterface:
    """Get the global LLM interface instance."""
    return LLMInterface.get_instance(model)

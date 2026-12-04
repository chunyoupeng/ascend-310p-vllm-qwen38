# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen4 native frontend (renderer, tokenizer mode, reasoning & tool parsers).

Backports ``vllm-project/vllm-ascend#24591`` (derived from ``vllm#71659``) for
``vllm-ascend:v0.34.0rc1-310p`` so ``Qwen4MoeForConditionalGeneration`` uses:
- ``tokenizer_mode="qwen4"`` (defaulted automatically when ``tokenizer_mode="auto"``)
- ``Qwen4Renderer`` (native segment-based chat encoding without a Jinja template)
- ``--reasoning-parser qwen4`` (``Qwen4ParserReasoningAdapter``)
- ``--tool-call-parser qwen4`` (``Qwen4EngineToolParser``)
"""

from __future__ import annotations

import dataclasses
import functools
import json
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

from transformers import PreTrainedTokenizerBase
from vllm.config.model import ModelConfig
from vllm.exceptions import VLLMValidationError
from vllm.logger import logger
from vllm.parser.engine.adapters import make_adapters
from vllm.parser.engine.parser_engine_config import ParserEngineConfig, ParserState
from vllm.parser.qwen3 import Qwen3Parser, qwen3_config
from vllm.reasoning import ReasoningParserManager
from vllm.renderers.chat_utils import (
    AsyncMultiModalItemTracker,
    BaseMultiModalItemTracker,
    ChatCompletionContentPartTextParam,
    ChatCompletionMessageParam,
    ConversationMessage,
    MultiModalItemTracker,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.renderers.inputs import DictPrompt
from vllm.renderers.inputs.preprocess import parse_dec_only_prompt
from vllm.renderers.params import ChatParams
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.hf import HfTokenizer, ThreadSafeHFTokenizerMixin
from vllm.tokenizers.registry import TokenizerRegistry
from vllm.tool_parsers import ToolParserManager
from vllm.utils.async_utils import make_async
from vllm.utils.func_utils import supports_kw

try:
    from vllm.renderers.base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
    from vllm.renderers.hf import BaseHfRenderer as _BaseQwen4Renderer
except ImportError:
    HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS = None  # type: ignore[assignment]
    from vllm.renderers.base import BaseRenderer as _BaseQwen4Renderer  # type: ignore[assignment]

try:
    from vllm.renderers.chat_utils.chat_message import (
        _postprocess_messages,
        parse_chat_message_content,
        parse_chat_message_content_parts,
    )
except ImportError:
    from vllm.renderers.chat_utils import (  # type: ignore[no-redef]
        _parse_chat_message_content as parse_chat_message_content,
    )
    from vllm.renderers.chat_utils import (
        _parse_chat_message_content_parts as parse_chat_message_content_parts,
    )
    from vllm.renderers.chat_utils import (
        _postprocess_messages,
    )

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.multimodal.inputs import MultiModalDataDict, MultiModalUUIDDict
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

_QWEN4_FRONTEND_MODE = "qwen4"
_QWEN4_MOE_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"


def _reorder_tool_results(
    messages: list[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    """Match Qwen4's rendering order before collecting multimodal payloads."""
    normalized: list[ChatCompletionMessageParam] = []
    id_index: dict[str, int] = {}
    i = 0
    while i < len(messages):
        message = messages[i]
        role = message.get("role")
        if role == "assistant":
            id_index = {}
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for position, tool_call in enumerate(tool_calls):
                    if not isinstance(tool_call, dict):
                        continue
                    call_id = tool_call.get("id")
                    if call_id is not None:
                        id_index.setdefault(str(call_id), position)
        if role != "tool":
            normalized.append(message)
            i += 1
            continue

        run: list[tuple[int, ChatCompletionMessageParam]] = []
        unresolved = False
        while i < len(messages) and messages[i].get("role") == "tool":
            tool_message = messages[i]
            call_id = tool_message.get("tool_call_id", tool_message.get("id"))
            position = id_index.get(str(call_id), -1) if call_id is not None else -1
            unresolved |= position < 0
            run.append((position, tool_message))
            i += 1
        if not unresolved:
            run.sort(key=lambda item: item[0])
        normalized.extend(item[1] for item in run)
    return normalized


def _parse_qwen4_tool_message(
    message: ChatCompletionMessageParam,
    mm_tracker: BaseMultiModalItemTracker,
    mm_processor_kwargs: dict[str, Any] | None = None,
) -> list[ConversationMessage]:
    """Parse a tool message without Jinja-oriented text-part joining."""
    content = message.get("content")
    if content is None:
        content = []
    elif isinstance(content, str):
        content = [ChatCompletionContentPartTextParam(type="text", text=content)]
    result = parse_chat_message_content_parts(
        "tool",
        content,  # type: ignore[arg-type]
        mm_tracker,
        wrap_dicts=True,
        interleave_strings=False,
        mm_processor_kwargs=mm_processor_kwargs,
    )
    for result_msg in result:
        if "tool_call_id" in message:
            result_msg["tool_call_id"] = message["tool_call_id"]  # type: ignore[typeddict-item]
        if "name" in message and isinstance(message["name"], str):
            result_msg["name"] = message["name"]
        if "task" in message and isinstance(message["task"], str):
            result_msg["task"] = message["task"]
    return result


def _parse_qwen4_messages(
    messages: list[ChatCompletionMessageParam],
    model_config: Any,
    media_io_kwargs: dict[str, dict[str, Any]] | None = None,
    mm_processor_kwargs: dict[str, Any] | None = None,
) -> tuple[
    list[ConversationMessage],
    MultiModalDataDict | None,
    MultiModalUUIDDict | None,
]:
    if supports_kw(parse_chat_messages, "normalize_for_jinja"):
        return parse_chat_messages(
            messages,
            model_config,
            content_format="openai",
            media_io_kwargs=media_io_kwargs,
            mm_processor_kwargs=mm_processor_kwargs,
            normalize_for_jinja=False,
        )

    conversation: list[ConversationMessage] = []
    mm_tracker = MultiModalItemTracker(
        model_config,
        media_io_kwargs=media_io_kwargs,
    )
    for msg in messages:
        if msg.get("role") == "tool":
            sub_messages = _parse_qwen4_tool_message(
                msg,
                mm_tracker,
                mm_processor_kwargs=mm_processor_kwargs,
            )
        else:
            sub_messages = parse_chat_message_content(
                msg,
                mm_tracker,
                "openai",
                interleave_strings=False,
                mm_processor_kwargs=mm_processor_kwargs,
            )
        conversation.extend(sub_messages)

    _postprocess_messages(conversation)
    mm_data, mm_uuids = mm_tracker.resolve_items()
    return conversation, mm_data, mm_uuids


async def _parse_qwen4_messages_async(
    messages: list[ChatCompletionMessageParam],
    model_config: Any,
    media_io_kwargs: dict[str, dict[str, Any]] | None = None,
    mm_processor_kwargs: dict[str, Any] | None = None,
) -> tuple[
    list[ConversationMessage],
    MultiModalDataDict | None,
    MultiModalUUIDDict | None,
]:
    if supports_kw(parse_chat_messages_async, "normalize_for_jinja"):
        return await parse_chat_messages_async(
            messages,
            model_config,
            content_format="openai",
            media_io_kwargs=media_io_kwargs,
            mm_processor_kwargs=mm_processor_kwargs,
            normalize_for_jinja=False,
        )

    conversation: list[ConversationMessage] = []
    mm_tracker = AsyncMultiModalItemTracker(
        model_config,
        media_io_kwargs=media_io_kwargs,
    )
    for msg in messages:
        if msg.get("role") == "tool":
            sub_messages = _parse_qwen4_tool_message(
                msg,
                mm_tracker,
                mm_processor_kwargs=mm_processor_kwargs,
            )
        else:
            sub_messages = parse_chat_message_content(
                msg,
                mm_tracker,
                "openai",
                interleave_strings=False,
                mm_processor_kwargs=mm_processor_kwargs,
            )
        conversation.extend(sub_messages)

    _postprocess_messages(conversation)
    mm_data, mm_uuids = await mm_tracker.resolve_items()
    return conversation, mm_data, mm_uuids


class Qwen4Renderer(_BaseQwen4Renderer[HfTokenizer]):  # type: ignore[misc]
    """Render prompts with the checkpoint's native Qwen4 chat encoder."""

    if HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS is not None:
        _server_owned_chat_template_kwargs = HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)
        self._apply_chat_template_async = make_async(
            self._apply_chat_template,
            executor=self._executor,
        )

    def _apply_chat_template(
        self,
        conversation: list[ConversationMessage],
        params: ChatParams,
    ) -> list[int]:
        tokenizer = self.get_tokenizer()
        # Unwrap TokenizerPool / ThreadSafeHFTokenizerMixin wrappers so
        # supports_kw inspects the concrete Qwen4Tokenizer.apply_chat_template
        # signature instead of (*args, **kwargs).
        raw_tok = getattr(tokenizer, "tokenizer", None) or getattr(tokenizer, "_tokenizer", None) or tokenizer
        tokenizer_cls: type[PreTrainedTokenizerBase] = type(raw_tok)
        if issubclass(tokenizer_cls, ThreadSafeHFTokenizerMixin):
            tokenizer_cls = cast(type[PreTrainedTokenizerBase], tokenizer_cls.__bases__[0])
        if (
            tokenizer_cls.apply_chat_template is PreTrainedTokenizerBase.apply_chat_template
            and type(tokenizer).apply_chat_template is PreTrainedTokenizerBase.apply_chat_template
        ):
            raise VLLMValidationError(
                "The qwen4 tokenizer mode requires native chat encoding.",
                parameter="tokenizer_mode",
            )

        kwargs = params.get_apply_chat_template_kwargs()
        if kwargs.pop("chat_template", None) is not None:
            raise VLLMValidationError(
                "Qwen4 native chat encoding does not accept a Jinja chat template.",
                parameter="chat_template",
            )
        if kwargs.pop("continue_final_message", False):
            raise VLLMValidationError(
                "Qwen4 native chat encoding does not support continuing a final message.",
                parameter="continue_final_message",
            )
        if "thinking" in kwargs:
            kwargs["enable_thinking"] = kwargs.pop("thinking")
        if kwargs.get("reasoning_effort") == "none":
            kwargs["reasoning_effort"] = "off"
        tools = kwargs.pop("tools", None)
        _qwen4_native_kwargs = frozenset(
            {"add_generation_prompt", "enable_thinking", "reasoning_effort", "preserve_thinking"}
        )
        kwargs = {
            key: value
            for key, value in kwargs.items()
            if key in _qwen4_native_kwargs
            or supports_kw(tokenizer_cls.apply_chat_template, key, allow_var_kwargs=False)
        }
        kwargs["tokenize"] = True
        return tokenizer.apply_chat_template(conversation, tools=tools, **kwargs)

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        messages = _reorder_tool_results(messages)
        conversation, mm_data, mm_uuids = _parse_qwen4_messages(
            messages,
            self.model_config,
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        prompt = parse_dec_only_prompt(self._apply_chat_template(conversation, params))
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return conversation, prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        messages = _reorder_tool_results(messages)
        conversation, mm_data, mm_uuids = await _parse_qwen4_messages_async(
            messages,
            self.model_config,
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        token_ids = await self._apply_chat_template_async(conversation, params)
        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return conversation, prompt


@functools.cache
def qwen4_config(thinking: bool) -> ParserEngineConfig:
    config = qwen3_config(
        thinking,
        name=Qwen4Parser.CONFIG_NAME,
        turn_boundary_tokens=Qwen4Parser.TURN_BOUNDARIES,
    )
    # Drop Qwen3's bare `<function=` fallback outside a `<tool_call>` block.
    transitions = dict(config.transitions)
    transitions.pop((ParserState.CONTENT, "FUNC_PREFIX"), None)
    return dataclasses.replace(config, transitions=transitions)


class Qwen4Parser(Qwen3Parser):
    """Qwen4 parser: the Qwen3 grammar with Qwen4's protocol rules."""

    CONFIG_NAME = "qwen4"

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        chat_kwargs = dict(kwargs.get("chat_template_kwargs") or {})
        toggle = chat_kwargs.get("thinking", chat_kwargs.get("enable_thinking"))
        effort = chat_kwargs.get("reasoning_effort")
        thinking = toggle is not False and effort not in ("off", "none")
        chat_kwargs["enable_thinking"] = thinking
        kwargs["chat_template_kwargs"] = chat_kwargs
        kwargs.setdefault("parser_engine_config", qwen4_config(thinking))
        super().__init__(tokenizer, tools, **kwargs)
        self._qwen4_stream_buf: str = ""
        self._qwen4_stream_emitted_tools: bool = False

    def _reset(self, *args: Any, **kwargs: Any) -> None:
        super()._reset(*args, **kwargs)
        # Note: adjust_initial_state_from_prompt() calls _reset() on the first
        # streaming delta, so do NOT wipe _qwen4_stream_buf here.

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        if "spaces_between_special_tokens" not in request.model_fields_set:
            request.spaces_between_special_tokens = False
        return request

    def extract_reasoning(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> tuple[str | None, str | None]:
        reasoning, content = super().extract_reasoning(model_output, request)
        if content is None and "</think>" in model_output:
            after_think = model_output.split("</think>", 1)[1].strip()
            if after_think and (
                "<tool_call>" in after_think
                or "<invoke " in after_think
                or "<function_call>" in after_think
                or "<function_name>" in after_think
            ):
                content = after_think
        return reasoning, content

    def parse(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
        enable_auto_tools: bool = False,
        model_output_token_ids: Sequence[int] = (),
    ):
        reasoning, content, tool_calls = super().parse(
            model_output,
            request,
            enable_auto_tools=enable_auto_tools,
            model_output_token_ids=model_output_token_ids,
        )
        if (
            not tool_calls
            and not getattr(self, "_skip_tool_parsing", False)
            and getattr(request, "tools", None)
        ):
            after_think = (
                model_output.split("</think>", 1)[1]
                if "</think>" in model_output
                else model_output
            )
            leading, fallback = _parse_xml_fallback_tool_calls(after_think, request)
            if fallback:
                from vllm.entrypoints.generate.base.protocol import FunctionCall, ToolCall

                tool_calls = [
                    FunctionCall(
                        id=ToolCall(type="function", function={"name": name, "arguments": args_json}).id,
                        name=name,
                        arguments=args_json,
                    )
                    for name, args_json in fallback
                ]
                content = leading
        return reasoning, content, tool_calls

    def parse_delta(
        self,
        delta_text: str,
        delta_token_ids: list[int],
        request: ChatCompletionRequest | ResponsesRequest,
        prompt_token_ids: list[int] | None = None,
        *,
        finished: bool,
    ):
        result = super().parse_delta(
            delta_text=delta_text,
            delta_token_ids=delta_token_ids,
            request=request,
            prompt_token_ids=prompt_token_ids,
            finished=finished,
        )
        self._qwen4_stream_buf += delta_text
        if result is not None and getattr(result, "tool_calls", None):
            self._qwen4_stream_emitted_tools = True
            return result
        if (
            not self._qwen4_stream_emitted_tools
            and not getattr(self, "_skip_tool_parsing", False)
            and getattr(request, "tools", None)
            and (
                finished
                or "</tool_call>" in self._qwen4_stream_buf
                or "</function_calls>" in self._qwen4_stream_buf
                or "</function_call>" in self._qwen4_stream_buf
            )
        ):
            after_think = (
                self._qwen4_stream_buf.split("</think>", 1)[1]
                if "</think>" in self._qwen4_stream_buf
                else self._qwen4_stream_buf
            )
            _, fallback = _parse_xml_fallback_tool_calls(after_think, request)
            if fallback:
                from vllm.entrypoints.generate.base.protocol import (
                    DeltaFunctionCall,
                    DeltaMessage,
                    DeltaToolCall,
                    ToolCall,
                )

                self._qwen4_stream_emitted_tools = True
                delta_calls = []
                for idx, (name, args_json) in enumerate(fallback):
                    tc_id = ToolCall(
                        type="function", function={"name": name, "arguments": args_json}
                    ).id
                    delta_calls.append(
                        DeltaToolCall(
                            index=idx,
                            id=tc_id,
                            type="function",
                            function=DeltaFunctionCall(name=name, arguments=args_json),
                        )
                    )
                if result is None:
                    result = DeltaMessage(tool_calls=delta_calls)
                else:
                    result.tool_calls = delta_calls
        return result


(
    Qwen4ParserReasoningAdapter,
    Qwen4ParserToolAdapter,
) = make_adapters(Qwen4Parser)


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_INVOKE_BLOCK_RE = re.compile(
    r"""<invoke\s+name\s*=\s*["']([^"']+)["']\s*>(.*?)</invoke>""",
    re.DOTALL,
)
_FUNC_TAG_BLOCK_RE = re.compile(
    r"<function>\s*<function_name>\s*([^<\s]+)\s*</function_name>(.*?)</function>",
    re.DOTALL,
)
_FUNC_CALL_BLOCK_RE = re.compile(
    r"<function_call>\s*(?:<name>\s*([^<\s]+)\s*</name>|([A-Za-z_][A-Za-z0-9_.-]*))\s*(.*?)\s*</function_call>",
    re.DOTALL,
)
_FUNC_EQ_BLOCK_RE = re.compile(
    r"<function=([^>\s]+)>\s*(.*?)</function>",
    re.DOTALL,
)
_PARAM_ATTR_RE = re.compile(
    r"""<parameter\s+name\s*=\s*["']([^"']+)["']\s*>(.*?)</parameter>""",
    re.DOTALL,
)
_PARAM_EQ_RE = re.compile(
    r"<parameter=([^>\s]+)>\s*(.*?)</parameter>",
    re.DOTALL,
)
_PARAM_SIMPLE_TAG_RE = re.compile(
    r"<([A-Za-z_][A-Za-z0-9_-]*)>(.*?)</\1>",
    re.DOTALL,
)


def _get_tool_param_types(request: Any, func_name: str) -> dict[str, str]:
    """Return {param_name: json_schema_type} for ``func_name`` if declared in request.tools."""
    tools = getattr(request, "tools", None) if request is not None else None
    if not tools:
        return {}
    for tool in tools:
        fn = getattr(tool, "function", None)
        if fn is None and isinstance(tool, dict):
            fn = tool.get("function")
        if fn is None:
            continue
        name = getattr(fn, "name", None) if not isinstance(fn, dict) else fn.get("name")
        if name != func_name:
            continue
        params = getattr(fn, "parameters", None) if not isinstance(fn, dict) else fn.get("parameters")
        if isinstance(params, dict) and isinstance(params.get("properties"), dict):
            return {
                k: str(v.get("type", ""))
                for k, v in params["properties"].items()
                if isinstance(v, dict)
            }
    return {}


def _coerce_param_value(raw_val: str, schema_type: str | None = None) -> Any:
    text = raw_val.strip()
    if schema_type == "string":
        # Strip optional outer JSON quotes only if the value was double-encoded.
        if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
            try:
                parsed = json.loads(text)
                if isinstance(parsed, str):
                    return parsed
            except Exception:
                pass
        return text
    if not text:
        return ""
    try:
        return json.loads(text)
    except Exception:
        pass
    if schema_type == "integer":
        try:
            return int(text)
        except Exception:
            pass
    elif schema_type == "number":
        try:
            return float(text)
        except Exception:
            pass
    elif schema_type == "boolean":
        low = text.lower()
        if low in ("true", "false"):
            return low == "true"
    return text


def _parse_params_xml(body: str, param_types: dict[str, str]) -> dict[str, Any]:
    args: dict[str, Any] = {}
    matches = _PARAM_ATTR_RE.findall(body) or _PARAM_EQ_RE.findall(body)
    if matches:
        for key, val in matches:
            k = key.strip()
            args[k] = _coerce_param_value(val, param_types.get(k))
        return args

    # Handle <arguments>{...}</arguments>, <parameters>{...}</parameters>, <parameter>{...}</parameter>, or nested <key>val</key>
    args_block = re.search(r"<arguments>(.*?)</arguments>", body, re.DOTALL)
    params_block = re.search(r"<parameters?>(.*?)</parameters?>", body, re.DOTALL)
    inner = (
        args_block.group(1).strip()
        if args_block
        else (params_block.group(1).strip() if params_block else body.strip())
    )
    if inner.startswith("{"):
        try:
            obj = json.loads(inner)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    for key, val in _PARAM_SIMPLE_TAG_RE.findall(inner):
        if key in ("function", "function_name", "function_calls", "parameters", "invoke", "tool_call"):
            continue
        args[key] = _coerce_param_value(val, param_types.get(key))
    return args


def _parse_xml_fallback_tool_calls(
    text: str,
    request: Any = None,
) -> tuple[str | None, list[tuple[str, str]]]:
    """Recover XML-invoke / function_call / function_name / JSON tool calls missed by strict Qwen4 grammar."""
    if (
        "<tool_call>" not in text
        and "<invoke " not in text
        and "<function_name>" not in text
        and "<function_call>" not in text
    ):
        return None, []

    blocks = _TOOL_CALL_BLOCK_RE.findall(text)
    if not blocks:
        # Handle unclosed trailing <tool_call> (e.g. EOS right after </invoke> or </function_calls>)
        idx = text.find("<tool_call>")
        if idx >= 0:
            blocks = [text[idx + len("<tool_call>") :]]
        else:
            blocks = [text]

    parsed: list[tuple[str, str]] = []
    for blk in blocks:
        blk_s = blk.strip()
        if not blk_s:
            continue
        invokes = _INVOKE_BLOCK_RE.findall(blk_s)
        if invokes:
            for fn_name, body in invokes:
                fn_name = fn_name.strip()
                ptypes = _get_tool_param_types(request, fn_name)
                args_dict = _parse_params_xml(body, ptypes)
                parsed.append((fn_name, json.dumps(args_dict, ensure_ascii=False)))
            continue

        func_tags = _FUNC_TAG_BLOCK_RE.findall(blk_s)
        if func_tags:
            for fn_name, body in func_tags:
                fn_name = fn_name.strip()
                ptypes = _get_tool_param_types(request, fn_name)
                args_dict = _parse_params_xml(body, ptypes)
                parsed.append((fn_name, json.dumps(args_dict, ensure_ascii=False)))
            continue

        func_calls = _FUNC_CALL_BLOCK_RE.findall(blk_s)
        if func_calls:
            for name_tag, name_bare, body in func_calls:
                fn_name = (name_tag or name_bare).strip()
                ptypes = _get_tool_param_types(request, fn_name)
                args_dict = _parse_params_xml(body, ptypes)
                parsed.append((fn_name, json.dumps(args_dict, ensure_ascii=False)))
            continue

        func_eqs = _FUNC_EQ_BLOCK_RE.findall(blk_s)
        if func_eqs:
            for fn_name, body in func_eqs:
                fn_name = fn_name.strip()
                ptypes = _get_tool_param_types(request, fn_name)
                args_dict = _parse_params_xml(body, ptypes)
                parsed.append((fn_name, json.dumps(args_dict, ensure_ascii=False)))
            continue

        # JSON object fallback inside <tool_call>{"name": ..., "arguments": ...}</tool_call>
        if blk_s.startswith("{"):
            try:
                obj = json.loads(blk_s)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    raw_args = obj.get("arguments", {})
                    args_str = (
                        raw_args
                        if isinstance(raw_args, str)
                        else json.dumps(raw_args, ensure_ascii=False)
                    )
                    parsed.append((obj["name"], args_str))
            except Exception:
                pass

    if not parsed:
        return None, []

    first_tag = text.find("<tool_call>")
    if first_tag < 0:
        first_tag = text.find("<function_calls>")
    if first_tag < 0:
        first_tag = text.find("<invoke ")
    leading = text[:first_tag].strip() if first_tag > 0 else None
    return (leading or None), parsed


class Qwen4EngineToolParser(Qwen4ParserToolAdapter):  # type: ignore[valid-type, misc]
    structural_tag_model = "qwen_3_coder"

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(tokenizer, tools, **kwargs)
        self._stream_last_text: str = ""
        self._stream_request: Any = None
        self._stream_emitted_tools: bool = False

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ):
        result = super().extract_tool_calls(model_output, request)
        if result.tools_called:
            return result
        leading, fallback = _parse_xml_fallback_tool_calls(model_output, request)
        if not fallback:
            return result
        from vllm.entrypoints.generate.base.protocol import (
            ExtractedToolCallInformation,
            FunctionCall,
            ToolCall,
        )

        calls = [
            ToolCall(
                type="function",
                function=FunctionCall(name=name, arguments=args_json),
            )
            for name, args_json in fallback
        ]
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=calls,
            content=leading,
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ):
        # For engine-based parsers, DelegatingParser passes only the current
        # chunk as current_text, so accumulate delta_text across the stream.
        if delta_text:
            self._stream_last_text += delta_text
        self._stream_request = request
        delta = super().extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request,
        )
        if delta is not None and getattr(delta, "tool_calls", None):
            self._stream_emitted_tools = True
            return delta
        if (
            not self._stream_emitted_tools
            and (
                "</tool_call>" in self._stream_last_text
                or "</function_calls>" in self._stream_last_text
                or "</function_call>" in self._stream_last_text
            )
        ):
            recovered = self._emit_streaming_fallback()
            if recovered is not None:
                return recovered
        return delta

    def finish_streaming(self):
        delta = super().finish_streaming()
        if delta is not None and getattr(delta, "tool_calls", None):
            self._stream_emitted_tools = True
            return delta
        if not self._stream_emitted_tools and self._stream_last_text:
            recovered = self._emit_streaming_fallback()
            if recovered is not None:
                return recovered
        return delta

    def _emit_streaming_fallback(self):
        _, fallback = _parse_xml_fallback_tool_calls(self._stream_last_text, self._stream_request)
        if not fallback:
            return None
        from vllm.entrypoints.generate.base.protocol import (
            DeltaFunctionCall,
            DeltaMessage,
            DeltaToolCall,
            ToolCall,
        )

        self._stream_emitted_tools = True
        delta_calls = []
        for idx, (name, args_json) in enumerate(fallback):
            # Reuse ToolCall's default id generator so IDs match vLLM format.
            tc_id = ToolCall(type="function", function={"name": name, "arguments": args_json}).id
            delta_calls.append(
                DeltaToolCall(
                    index=idx,
                    id=tc_id,
                    type="function",
                    function=DeltaFunctionCall(name=name, arguments=args_json),
                )
            )
        return DeltaMessage(tool_calls=delta_calls)


def _patch_model_config_tokenizer_mode() -> None:
    if getattr(ModelConfig.__post_init__, "_qwen4_310p_frontend_patched", False):
        return

    orig_post_init = ModelConfig.__post_init__

    @functools.wraps(orig_post_init)
    def _qwen4_model_config_post_init(self: ModelConfig, *args: Any, **kwargs: Any) -> None:
        orig_post_init(self, *args, **kwargs)
        if self.tokenizer_mode == "auto" and getattr(self, "_architecture", None) == _QWEN4_MOE_ARCHITECTURE:
            self.tokenizer_mode = _QWEN4_FRONTEND_MODE
            logger.info(
                "Defaulting to tokenizer_mode=%r for %s",
                self.tokenizer_mode,
                self._architecture,
            )

    _qwen4_model_config_post_init._qwen4_310p_frontend_patched = True  # type: ignore[attr-defined]
    ModelConfig.__post_init__ = _qwen4_model_config_post_init  # type: ignore[method-assign]


def apply_qwen4_frontend_patch() -> None:
    """Register Qwen4 frontend components unless upstream already provides them."""
    module_name = __name__

    if _QWEN4_FRONTEND_MODE not in TokenizerRegistry.tokenizers:
        TokenizerRegistry.register(
            _QWEN4_FRONTEND_MODE,
            "vllm.tokenizers.hf",
            "CachedHfTokenizer",
        )

    if _QWEN4_FRONTEND_MODE not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register(
            _QWEN4_FRONTEND_MODE,
            module_name,
            "Qwen4Renderer",
        )

    if (
        _QWEN4_FRONTEND_MODE not in ReasoningParserManager.reasoning_parsers
        and _QWEN4_FRONTEND_MODE not in ReasoningParserManager.lazy_parsers
    ):
        ReasoningParserManager.register_lazy_module(
            _QWEN4_FRONTEND_MODE,
            module_name,
            "Qwen4ParserReasoningAdapter",
        )

    if (
        _QWEN4_FRONTEND_MODE not in ToolParserManager.tool_parsers
        and _QWEN4_FRONTEND_MODE not in ToolParserManager.lazy_parsers
    ):
        ToolParserManager.register_lazy_module(
            _QWEN4_FRONTEND_MODE,
            module_name,
            "Qwen4EngineToolParser",
        )

    _patch_model_config_tokenizer_mode()


__all__ = [
    "Qwen4EngineToolParser",
    "Qwen4Parser",
    "Qwen4ParserReasoningAdapter",
    "Qwen4ParserToolAdapter",
    "Qwen4Renderer",
    "_reorder_tool_results",
    "apply_qwen4_frontend_patch",
    "qwen4_config",
]

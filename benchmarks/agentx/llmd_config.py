from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

_Config = dict[str, object]
_LOOPBACK = "127.0.0.1"
_RANKS = 4
_DEP8_RANKS = 8
_SUPPORTED_RANKS = (4, _DEP8_RANKS)
_CIRCUIT_BREAKER_LIMIT = 2048
_PREFILL_PATH = "/metrics/dep_prefill"
_TYPE = "type.googleapis.com/envoy.extensions."
_EXT_PROC = "envoy.filters.http.ext_proc"
_EXT_PROC_MARKER = "x-sglang-ext-proc"
_STREAM_STATUS = "x-sglang-stream-status"
_DESTINATION = "x-gateway-destination-endpoint"
_HTTP_OPTIONS = "envoy.extensions.upstreams.http.v3.HttpProtocolOptions"


def _prefill_plugins() -> list[_Config]:
    attribute = "PendingPrefillRows"
    engine = "native-dep"
    metric = {
        "attributeKey": attribute,
        "metricSpec": "sglang_cpp:dep_pending_prefill_rows",
    }
    return [
        {
            "type": "metrics-data-source",
            "parameters": {"path": _PREFILL_PATH, "interval": "100ms"},
        },
        {
            "type": "core-metrics-extractor",
            "parameters": {
                "defaultEngine": engine,
                "filterByRank": True,
                "engineConfigs": [
                    {"name": engine, "rankLabelName": "dp_rank", "customMetrics": [metric]},
                ],
            },
        },
        {
            "type": "endpoint-attribute-scorer",
            "parameters": {
                "attributeKey": attribute,
                "algorithm": {
                    "type": "linear_lower_is_better",
                    "normalization": {"fixedRange": {"min": 0, "max": 131072}},
                },
            },
        },
    ]


def _picker(inventory: Path, ranks: int = _RANKS) -> _Config:
    prefill_weight = 0.015625 if ranks >= _DEP8_RANKS else 0.03125
    return {
        "apiVersion": "llm-d.ai/v1",
        "kind": "EndpointPickerConfig",
        "plugins": [
            {
                "type": "file-discovery",
                "parameters": {"path": str(inventory), "watchFile": False},
            },
            {"type": "passthrough-parser"},
            {
                "type": "session-affinity-filter",
                "parameters": {
                    "strategy": "session_id",
                    "sessionIdConfig": {
                        "sources": [{"header": "x-correlation-id"}],
                        "evictionTtlSeconds": 7200,
                    },
                },
            },
            {"type": "inflight-load-producer"},
            {
                "type": "concurrency-detector",
                "parameters": {
                    "concurrencyMode": "requests",
                    "maxConcurrency": 64,
                    "failOpen": True,
                },
            },
            {"type": "active-request-scorer"},
            *_prefill_plugins(),
            {"type": "max-score-picker"},
        ],
        "dataLayer": {
            "injectDefaults": False,
            "discovery": {"endpoints": {"pluginRef": "file-discovery"}},
            "sources": [
                {
                    "pluginRef": "metrics-data-source",
                    "extractors": [{"pluginRef": "core-metrics-extractor"}],
                },
            ],
        },
        "requestHandler": {
            "parsers": [{"pluginRef": "passthrough-parser"}],
            "requestStreamUsage": False,
            "propagatePriority": False,
        },
        "flowControl": {"saturationDetector": {"pluginRef": "concurrency-detector"}},
        "schedulingProfiles": [
            {
                "name": "default",
                "plugins": [
                    {"pluginRef": "session-affinity-filter"},
                    {"pluginRef": "concurrency-detector"},
                    {"pluginRef": "active-request-scorer", "weight": 1},
                    {"pluginRef": "endpoint-attribute-scorer", "weight": prefill_weight},
                    {"pluginRef": "max-score-picker"},
                ],
            },
        ],
    }


def _address(port: int) -> _Config:
    return {"socket_address": {"address": _LOOPBACK, "port_value": port}}


def _cluster(name: str, port: int | None = None) -> _Config:
    if name == "epp":
        keepalive = {"interval": "15s", "timeout": "3s"}
        protocol = {
            "http2_protocol_options": {
                "connection_keepalive": keepalive,
                "max_concurrent_streams": _CIRCUIT_BREAKER_LIMIT,
            },
        }
    else:
        options = {"enable_trailers": True} if name == "inference" else {}
        protocol = {"http_protocol_options": options}
    cluster: _Config = {
        "name": name,
        "connect_timeout": "2s",
        "circuit_breakers": {
            "thresholds": [
                {
                    "max_connections": _CIRCUIT_BREAKER_LIMIT,
                    "max_pending_requests": _CIRCUIT_BREAKER_LIMIT,
                    "max_requests": _CIRCUIT_BREAKER_LIMIT,
                    "max_retries": 3,
                },
            ],
        },
        "typed_extension_protocol_options": {
            _HTTP_OPTIONS: {
                "@type": f"type.googleapis.com/{_HTTP_OPTIONS}",
                "explicit_http_config": protocol,
            },
        },
    }
    if port is None:
        cluster.update(
            type="ORIGINAL_DST",
            lb_policy="CLUSTER_PROVIDED",
            original_dst_lb_config={
                "metadata_key": {"key": "envoy.lb", "path": [{"key": _DESTINATION}]},
            },
        )
    else:
        endpoint = {"endpoint": {"address": _address(port)}}
        cluster.update(
            type="STATIC",
            load_assignment={"cluster_name": name, "endpoints": [{"lb_endpoints": [endpoint]}]},
        )
    return cluster


def _tls(runtime: Path) -> _Config:
    return {
        "name": "envoy.transport_sockets.tls",
        "typed_config": {
            "@type": f"{_TYPE}transport_sockets.tls.v3.UpstreamTlsContext",
            "sni": "epp",
            "common_tls_context": {
                "alpn_protocols": ["h2"],
                "tls_certificates": [
                    {
                        "certificate_chain": {"filename": str(runtime / "client.crt")},
                        "private_key": {"filename": str(runtime / "client.key")},
                    },
                ],
                "validation_context": {
                    "trusted_ca": {"filename": str(runtime / "ca.crt")},
                    "match_typed_subject_alt_names": [
                        {"san_type": "DNS", "matcher": {"exact": "epp"}},
                    ],
                },
            },
        },
    }


def _processing_mode() -> _Config:
    return {
        "request_header_mode": "SEND",
        "request_body_mode": "FULL_DUPLEX_STREAMED",
        "request_trailer_mode": "SEND",
        "response_header_mode": "SEND",
        "response_body_mode": "NONE",
        "response_trailer_mode": "SEND",
    }


def _processor() -> _Config:
    headers = (
        ":method",
        ":path",
        ":status",
        "content-type",
        "content-length",
        "x-request-id",
        "x-correlation-id",
        _STREAM_STATUS,
    )
    return {
        "name": _EXT_PROC,
        "typed_config": {
            "@type": f"{_TYPE}filters.http.ext_proc.v3.ExternalProcessor",
            "grpc_service": {"envoy_grpc": {"cluster_name": "epp", "authority": "epp"}},
            "failure_mode_allow": False,
            "status_on_error": {"code": 503},
            "forward_rules": {"allowed_headers": {"patterns": [{"exact": h} for h in headers]}},
            "metadata_options": {"receiving_namespaces": {"untyped": ["envoy.lb"]}},
            "processing_mode": _processing_mode(),
            "message_timeout": "5s",
            "allow_content_length_header": True,
        },
    }


def _strip_internal_headers() -> _Config:
    extension = "http.early_header_mutation.header_mutation"
    prefixes = ("envoy-", "gateway-", "llm-d-", "data-parallel-", "kv-cache-", "slo-")
    return {
        "name": f"envoy.{extension}",
        "typed_config": {
            "@type": f"{_TYPE}{extension}.v3.HeaderMutation",
            "mutations": [
                *({"remove_on_match": {"key_matcher": {"prefix": f"x-{p}"}}} for p in prefixes),
                {"remove": "x-prefiller-host-port"},
                {"remove": "x-encoder-hosts-ports"},
                {"remove": _EXT_PROC_MARKER},
                {"remove": _STREAM_STATUS},
            ],
        },
    }


def _route(name: str, method: str = "", pattern: str = "/") -> _Config:
    control = name == "control"
    route: _Config = {
        "name": name,
        "route": {"cluster": "control" if control else "inference", "timeout": "0s"},
    }
    if method:
        route["match"] = {
            "safe_regex": {"regex": pattern},
            "headers": [{"name": ":method", "string_match": {"safe_regex": {"regex": method}}}],
        }
    else:
        route["match"] = {"prefix": pattern}
    if control:
        route["typed_per_filter_config"] = {
            _EXT_PROC: {
                "@type": f"{_TYPE}filters.http.ext_proc.v3.ExtProcPerRoute",
                "disabled": True,
            },
        }
    else:
        route["request_headers_to_add"] = [
            {
                "header": {"key": _EXT_PROC_MARKER, "value": "trailers"},
                "append_action": "OVERWRITE_IF_EXISTS_OR_ADD",
            },
        ]
        route["response_headers_to_remove"] = ["trailer"]
    return route


def _ollama_path(path: str) -> str:
    prefix, template, _ = path.partition("{")
    return re.escape(prefix) + (".*" if template else "/*")


def _ollama_control(path: str) -> str:
    if path == "/":
        return "/+"
    converters = {
        "str": "[^/]+",
        "path": ".*",
        "int": "[0-9]+",
        "float": r"[0-9]+(?:\.[0-9]+)?",
        "uuid": "[0-9a-fA-F]{8}(?:-?[0-9a-fA-F]{4}){3}-?[0-9a-fA-F]{12}",
    }
    parameter = r"\{[a-zA-Z_][a-zA-Z0-9_]*(?::([a-zA-Z_][a-zA-Z0-9_]*))?\}"
    parts = []
    start = 0
    for match in re.finditer(parameter, path):
        parts.append(re.escape(path[start : match.start()]))
        parts.append(converters[match[1] or "str"])
        start = match.end()
    parts.append(re.escape(path[start:]))
    if not path.endswith("/"):
        parts.append("/*")
    return "".join(parts)


def _routes() -> list[_Config]:
    chat = os.environ.get("SGLANG_OLLAMA_CHAT_ROUTE", "/api/chat")
    generate = os.environ.get("SGLANG_OLLAMA_GENERATE_ROUTE", "/api/generate")
    root = os.environ.get("SGLANG_OLLAMA_ROOT_ROUTE", "/")
    tags = os.environ.get("SGLANG_OLLAMA_TAGS_ROUTE", "/api/tags")
    show = os.environ.get("SGLANG_OLLAMA_SHOW_ROUTE", "/api/show")
    routes = [
        _route("control", "GET", "/(?:ready|health|_runtime)"),
        _route("control", "POST", "/_runtime/(?:reload|plug|unplug)"),
        _route("control", "GET", "/(?:metrics|(?:get_)?(?:model|server)_info)/*"),
        _route("control", "GET", f"{_PREFILL_PATH}/*"),
        _route("control", "GET", "/v1/(?:loads|models(?:/[^/%]+)?|responses/[^/%]+)/*"),
        _route("control", "GET|POST", "/(?:flush_cache|open_session|close_session)/*"),
        _route("control", "POST", "/(?:v1/responses/[^/%]+/cancel|abort_request)/*"),
        _route(
            "control",
            "POST",
            "/(?:(?:v1/)?(?:de)?tokenize|separate_reasoning|parse_function_call)/*",
        ),
        _route(
            "inference",
            "POST",
            "/(?:generate|v1/(?:(?:chat/)?completions|responses|score|decisions))/*",
        ),
        _route("ollama", "POST", _ollama_path(chat)),
        _route("ollama", "POST", _ollama_path(generate)),
        _route("ollama", "POST", "/.*%[0-9a-fA-F]{2}.*"),
        _route("control", "POST", "/(?:start_profile|stop_profile|reset_prefix_cache)/*"),
        _route("control", "POST", "/v1/messages/count_tokens/*"),
    ]
    if root != "/" or tags != "/api/tags":
        routes.append(_route("inference", "GET", "/(?:health_generate/*|.*%[0-9a-fA-F]{2}.*)"))
    routes.extend(
        [
            _route("control", "GET|HEAD", _ollama_control(root)),
            _route("control", "GET", _ollama_control(tags)),
            _route("control", "POST", _ollama_control(show)),
            _route("inference"),
        ],
    )
    return routes


def _access_log(log_dir: Path) -> _Config:
    fields = {
        "start_time": "%START_TIME%",
        "request_id": "%REQ(X-REQUEST-ID)%",
        "correlation_id": "%REQ(X-CORRELATION-ID)%",
        "route": "%ROUTE_NAME%",
        "upstream": "%UPSTREAM_HOST%",
        "destination": f"%DYNAMIC_METADATA(envoy.lb:{_DESTINATION})%",
        "status": "%RESPONSE_CODE%",
        "flags": "%RESPONSE_FLAGS%",
        "duration_ms": "%DURATION%",
    }
    return {
        "name": "envoy.access_loggers.file",
        "typed_config": {
            "@type": f"{_TYPE}access_loggers.file.v3.FileAccessLog",
            "path": str(log_dir / "access.jsonl"),
            "log_format": {"json_format": fields},
        },
    }


def _listener(port: int, log_dir: Path) -> _Config:
    manager = {
        "@type": f"{_TYPE}filters.network.http_connection_manager.v3.HttpConnectionManager",
        "stat_prefix": "gateway",
        "stream_idle_timeout": "7200s",
        "normalize_path": False,
        "preserve_external_request_id": True,
        "request_id_extension": {
            "typed_config": {
                "@type": f"{_TYPE}request_id.uuid.v3.UuidRequestIdConfig",
                "pack_trace_reason": False,
            },
        },
        "early_header_mutation_extensions": [_strip_internal_headers()],
        "route_config": {
            "name": "gateway",
            "virtual_hosts": [{"name": "native", "domains": ["*"], "routes": _routes()}],
        },
        "http_filters": [
            _processor(),
            {
                "name": "envoy.filters.http.router",
                "typed_config": {
                    "@type": f"{_TYPE}filters.http.router.v3.Router",
                    "suppress_envoy_headers": True,
                },
            },
        ],
        "access_log": [_access_log(log_dir)],
    }
    http = {"name": "envoy.filters.network.http_connection_manager", "typed_config": manager}
    return {
        "name": "gateway",
        "address": _address(port),
        "enable_reuse_port": False,
        "filter_chains": [{"filters": [http]}],
    }


def write_configs(
    runtime_dir: Path,
    gateway_port: int,
    log_dir: Path | None = None,
    ranks: int = _RANKS,
) -> None:
    if ranks not in _SUPPORTED_RANKS:
        raise ValueError(f"Unsupported DP ranks {ranks}; expected {_SUPPORTED_RANKS}")
    runtime = runtime_dir.resolve()
    inventory = runtime / "endpoints.yaml"
    endpoints = [
        {
            "name": f"dp-{rank}",
            "address": _LOOPBACK,
            "port": str(gateway_port + 1 + rank),
            "rankIndex": rank,
        }
        for rank in range(ranks)
    ]
    epp = _cluster("epp", gateway_port + 1 + ranks)
    epp["transport_socket"] = _tls(runtime)
    envoy = {
        "admin": {"address": {"pipe": {"path": str(runtime / "admin.sock")}}},
        "static_resources": {
            "listeners": [_listener(gateway_port, (log_dir or runtime).resolve())],
            "clusters": [_cluster("control", gateway_port + 1), _cluster("inference"), epp],
        },
    }
    for path, config in (
        (inventory, {"endpoints": endpoints}),
        (runtime / "epp.yaml", _picker(inventory, ranks=ranks)),
        (runtime / "envoy.yaml", envoy),
    ):
        with path.open("x", encoding="utf-8") as output:
            json.dump(config, output, indent=2)
            output.write("\n")

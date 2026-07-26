from __future__ import annotations

import json
from pathlib import Path

import pytest

from shanghai_hotel_data import flyai
from shanghai_hotel_data.flyai import (
    FlyAIClient,
    FlyAIFatalError,
    FlyAIRiskControlError,
    build_search_hotel_arguments,
    parse_cny_price,
    parse_hotel_search_response,
)


def _payload(items: list[dict[str, object]]) -> dict[str, object]:
    return {"data": {"itemList": items}}


def test_build_search_hotel_arguments_is_exact() -> None:
    arguments = build_search_hotel_arguments(
        destination_name="上海",
        poi_name="外滩-南京东路",
        checkin_date="2099-09-25",
        checkout_date="2099-09-26",
    )

    assert arguments == [
        "search-hotel",
        "--dest-name",
        "上海",
        "--poi-name",
        "外滩-南京东路",
        "--hotel-types",
        "酒店",
        "--sort",
        "distance_asc",
        "--check-in-date",
        "2099-09-25",
        "--check-out-date",
        "2099-09-26",
    ]


def test_build_search_hotel_arguments_supports_sort_and_optional_stars() -> None:
    arguments = build_search_hotel_arguments(
        destination_name="上海",
        poi_name="上海欢乐谷",
        hotel_types="酒店",
        sort="price_desc",
        hotel_stars="4",
        checkin_date="2099-10-01",
        checkout_date="2099-10-02",
    )

    assert arguments[arguments.index("--sort") + 1] == "price_desc"
    assert arguments[arguments.index("--hotel-stars") + 1] == "4"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("¥618起", 618.0),
        ("￥ 1,234.50", 1234.5),
        (688, 688.0),
        ("USD 618", None),
        ("价格暂不可见", None),
        (None, None),
    ],
)
def test_parse_cny_price(raw: object, expected: float | None) -> None:
    assert parse_cny_price(raw) == expected


def test_parser_keeps_missing_price_and_deduplicates_shid_by_first_rank() -> None:
    rows, missing = parse_hotel_search_response(
        _payload(
            [
                {
                    "shId": "1001",
                    "name": "甲酒店",
                    "address": "上海市甲路",
                    "longitude": 121.5,
                    "latitude": 31.2,
                    "price": "¥618",
                },
                {"shId": "1001", "name": "重复甲酒店", "price": "¥599"},
                {"shId": "1002", "name": "乙酒店"},
                {"name": "没有ID的酒店", "price": "¥500"},
            ]
        )
    )

    assert len(rows) == 2
    assert rows[0]["flyai_shid"] == "1001"
    assert rows[0]["search_rank"] == 1
    assert rows[0]["display_price"] == 618
    assert rows[1]["flyai_shid"] == "1002"
    assert rows[1]["price_visible"] is False
    assert rows[1]["display_price"] is None
    assert missing == 1


class Completed:
    returncode = 0
    stdout = '{"data":{"itemList":[]}}'
    stderr = ""


def test_client_passes_key_only_through_environment(
    tmp_path: Path, monkeypatch
) -> None:
    bundle = (
        tmp_path
        / "node_modules"
        / "@fly-ai"
        / "flyai-cli"
        / "dist"
        / "flyai-bundle.cjs"
    )
    bundle.parent.mkdir(parents=True)
    bundle.write_text("", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_run(command: list[str], **kwargs: object) -> Completed:
        captured["command"] = command
        captured["environment"] = kwargs["env"]
        return Completed()

    monkeypatch.setattr(flyai.subprocess, "run", fake_run)
    secret = "flyai-secret-never-log"
    client = FlyAIClient(
        secret,
        project_root=tmp_path,
        node_executable="node",
        retry_backoff_seconds=0,
    )
    client.search_hotels(
        destination_name="上海",
        poi_name="外滩",
        checkin_date="2099-09-25",
        checkout_date="2099-09-26",
    )

    assert secret not in " ".join(captured["command"])  # type: ignore[arg-type]
    environment = captured["environment"]
    assert isinstance(environment, dict)
    assert environment["FLYAI_API_KEY"] == secret


class FatalCompleted:
    returncode = 1
    stdout = ""
    stderr = "Unauthorized: invalid API key"


def test_auth_error_stops_without_retry(tmp_path: Path, monkeypatch) -> None:
    bundle = (
        tmp_path
        / "node_modules"
        / "@fly-ai"
        / "flyai-cli"
        / "dist"
        / "flyai-bundle.cjs"
    )
    bundle.parent.mkdir(parents=True)
    bundle.write_text("", encoding="utf-8")
    calls = 0

    def fake_run(*args: object, **kwargs: object) -> FatalCompleted:
        nonlocal calls
        calls += 1
        return FatalCompleted()

    monkeypatch.setattr(flyai.subprocess, "run", fake_run)
    client = FlyAIClient(
        "bad-key",
        project_root=tmp_path,
        node_executable="node",
        retry_backoff_seconds=0,
    )
    with pytest.raises(FlyAIFatalError):
        client.search_hotels(
            destination_name="上海",
            poi_name="外滩",
            checkin_date="2099-09-25",
            checkout_date="2099-09-26",
        )
    assert calls == 1


def test_error_message_redacts_key(tmp_path: Path, monkeypatch) -> None:
    bundle = (
        tmp_path
        / "node_modules"
        / "@fly-ai"
        / "flyai-cli"
        / "dist"
        / "flyai-bundle.cjs"
    )
    bundle.parent.mkdir(parents=True)
    bundle.write_text("", encoding="utf-8")
    secret = "secret-that-must-be-redacted"

    class EchoedSecret:
        returncode = 1
        stdout = ""
        stderr = f"Unauthorized API key: {secret}"

    monkeypatch.setattr(flyai.subprocess, "run", lambda *args, **kwargs: EchoedSecret())
    client = FlyAIClient(secret, project_root=tmp_path, node_executable="node")
    with pytest.raises(FlyAIFatalError) as captured:
        client.search_hotels(
            destination_name="上海",
            poi_name="外滩",
            checkin_date="2099-09-25",
            checkout_date="2099-09-26",
        )
    assert secret not in str(captured.value)
    assert "***" in str(captured.value)


def test_cli_offline_stub_is_treated_as_fatal_configuration_error(
    tmp_path: Path, monkeypatch
) -> None:
    bundle = (
        tmp_path
        / "node_modules"
        / "@fly-ai"
        / "flyai-cli"
        / "dist"
        / "flyai-bundle.cjs"
    )
    bundle.parent.mkdir(parents=True)
    bundle.write_text("", encoding="utf-8")

    class OfflineStub:
        returncode = 0
        stdout = '{"tool":"search_hotels","arguments":{"destName":"上海"}}'
        stderr = "SYSTEM_ERROR"

    monkeypatch.setattr(flyai.subprocess, "run", lambda *args, **kwargs: OfflineStub())
    client = FlyAIClient("configured-key", project_root=tmp_path, node_executable="node")
    with pytest.raises(FlyAIFatalError, match="未连接到服务"):
        client.search_hotels(
            destination_name="上海",
            poi_name="外滩",
            checkin_date="2099-09-25",
            checkout_date="2099-09-26",
        )


def test_parameter_error_stops_without_retry(tmp_path: Path, monkeypatch) -> None:
    bundle = (
        tmp_path
        / "node_modules"
        / "@fly-ai"
        / "flyai-cli"
        / "dist"
        / "flyai-bundle.cjs"
    )
    bundle.parent.mkdir(parents=True)
    bundle.write_text("", encoding="utf-8")
    calls = 0

    class ParameterError:
        returncode = 1
        stdout = ""
        stderr = "Error: --sort must be one of distance_asc"

    def fake_run(*args: object, **kwargs: object) -> ParameterError:
        nonlocal calls
        calls += 1
        return ParameterError()

    monkeypatch.setattr(flyai.subprocess, "run", fake_run)
    client = FlyAIClient("key", project_root=tmp_path, node_executable="node")
    with pytest.raises(FlyAIFatalError):
        client.search_hotels(
            destination_name="上海",
            poi_name="外滩",
            checkin_date="2099-09-25",
            checkout_date="2099-09-26",
        )
    assert calls == 1


def test_risk_control_is_exposed_to_orchestrator_without_client_retry(
    tmp_path: Path, monkeypatch
) -> None:
    bundle = (
        tmp_path
        / "node_modules"
        / "@fly-ai"
        / "flyai-cli"
        / "dist"
        / "flyai-bundle.cjs"
    )
    bundle.parent.mkdir(parents=True)
    bundle.write_text("", encoding="utf-8")
    calls = 0

    class RiskControlled:
        returncode = 3221226505
        stdout = ""
        stderr = (
            "MCP HTTP 403: Abnormal access behavior detected by risk control\n"
            "Assertion failed: !(handle->flags & UV_HANDLE_CLOSING)"
        )

    def fake_run(*args: object, **kwargs: object) -> RiskControlled:
        nonlocal calls
        calls += 1
        return RiskControlled()

    monkeypatch.setattr(flyai.subprocess, "run", fake_run)
    client = FlyAIClient("key", project_root=tmp_path, node_executable="node")

    with pytest.raises(
        FlyAIRiskControlError,
        match="采集编排器将保存断点并按配置冷却后重试",
    ):
        client.search_hotels(
            destination_name="上海",
            poi_name="外滩",
            checkin_date="2099-09-25",
            checkout_date="2099-09-26",
        )
    assert calls == 1
    assert client.retry_count == 0


def test_transient_process_error_retries(tmp_path: Path, monkeypatch) -> None:
    bundle = (
        tmp_path
        / "node_modules"
        / "@fly-ai"
        / "flyai-cli"
        / "dist"
        / "flyai-bundle.cjs"
    )
    bundle.parent.mkdir(parents=True)
    bundle.write_text("", encoding="utf-8")
    calls = 0

    class Transient:
        returncode = 1
        stdout = ""
        stderr = "ECONNRESET"

    def fake_run(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return Transient() if calls == 1 else Completed()

    monkeypatch.setattr(flyai.subprocess, "run", fake_run)
    monkeypatch.setattr(flyai.time, "sleep", lambda _: None)
    client = FlyAIClient(
        "key",
        project_root=tmp_path,
        node_executable="node",
        retry_backoff_seconds=0,
    )
    result = client.search_hotels(
        destination_name="上海",
        poi_name="外滩",
        checkin_date="2099-09-25",
        checkout_date="2099-09-26",
    )
    assert "data" in result
    assert calls == 2
    assert client.retry_count == 1


def test_windows_libuv_abort_after_successful_response_is_accepted(
    tmp_path: Path, monkeypatch
) -> None:
    bundle = (
        tmp_path
        / "node_modules"
        / "@fly-ai"
        / "flyai-cli"
        / "dist"
        / "flyai-bundle.cjs"
    )
    bundle.parent.mkdir(parents=True)
    bundle.write_text("", encoding="utf-8")
    calls = 0

    class LibuvAbortAfterResponse:
        returncode = 3221226505
        stdout = json.dumps(
            {
                "data": {"itemList": [{"shId": "50192981", "price": "¥177"}]},
                "message": "success",
                "status": 0,
                "systemMessage": None,
            },
            ensure_ascii=False,
        )
        stderr = (
            "Assertion failed: !(handle->flags & UV_HANDLE_CLOSING), "
            "file src\\win\\async.c, line 94"
        )

    def fake_run(*args: object, **kwargs: object) -> LibuvAbortAfterResponse:
        nonlocal calls
        calls += 1
        return LibuvAbortAfterResponse()

    monkeypatch.setattr(flyai.subprocess, "run", fake_run)
    client = FlyAIClient(
        "key",
        project_root=tmp_path,
        node_executable="node",
        retry_backoff_seconds=0,
    )

    result = client.search_hotels(
        destination_name="上海",
        poi_name="上海迪士尼度假区",
        checkin_date="2099-09-25",
        checkout_date="2099-09-26",
    )

    assert result["status"] == 0
    assert result["data"]["itemList"][0]["shId"] == "50192981"
    assert calls == 1
    assert client.retry_count == 0


def test_nonzero_exit_with_ambiguous_json_is_not_accepted(
    tmp_path: Path, monkeypatch
) -> None:
    bundle = (
        tmp_path
        / "node_modules"
        / "@fly-ai"
        / "flyai-cli"
        / "dist"
        / "flyai-bundle.cjs"
    )
    bundle.parent.mkdir(parents=True)
    bundle.write_text("", encoding="utf-8")

    class AmbiguousFailure:
        returncode = 3221226505
        stdout = '{"data":{"itemList":[]}}'
        stderr = "Assertion failed"

    monkeypatch.setattr(
        flyai.subprocess, "run", lambda *args, **kwargs: AmbiguousFailure()
    )
    client = FlyAIClient(
        "key",
        project_root=tmp_path,
        node_executable="node",
        max_retries=0,
    )

    with pytest.raises(flyai.FlyAIError, match="退出码3221226505"):
        client.search_hotels(
            destination_name="上海",
            poi_name="外滩",
            checkin_date="2099-09-25",
            checkout_date="2099-09-26",
        )

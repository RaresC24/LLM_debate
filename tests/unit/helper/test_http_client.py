from collections.abc import Callable, Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from pydantic import SecretStr

from arena.config.settings import HttpClientSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HTTP_MAX_ATTEMPTS, HttpClient
from arena.models.http import HttpMethod

SLEEP_PATH = "arena.helper.http_client.asyncio.sleep"
LOGGER_PATH = "arena.helper.http_client.logger"
RESOURCE_URL = "https://api.example.test/resources"


def build_http_client(
    handler: Callable[[httpx.Request], httpx.Response],
) -> HttpClient:
    return HttpClient(HttpClientSettings(), transport=httpx.MockTransport(handler))


class TestHttpClient:
    @pytest.fixture(autouse=True)
    def sleep_mock(self) -> Iterator[AsyncMock]:
        with patch(SLEEP_PATH, new=AsyncMock()) as sleep_mock:
            yield sleep_mock

    @pytest.mark.asyncio
    async def test_send_request_returns_json_body_and_sends_bearer_token(
        self,
    ) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(200, json={"name": "first"})

        http_response_model = await build_http_client(answer).send_request(
            HttpMethod.GET, RESOURCE_URL, bearer_token=SecretStr("secret-token")
        )

        assert http_response_model.status_code == 200
        assert http_response_model.json_body == {"name": "first"}
        assert sent_requests[0].headers["Authorization"] == "Bearer secret-token"

    @pytest.mark.asyncio
    async def test_send_request_returns_no_json_body_when_answer_is_not_json(
        self,
    ) -> None:
        http_response_model = await build_http_client(
            lambda request: httpx.Response(200, text="<html></html>")
        ).send_request(HttpMethod.GET, RESOURCE_URL)

        assert http_response_model.json_body is None
        assert http_response_model.text == "<html></html>"

    @pytest.mark.asyncio
    async def test_send_request_retries_get_when_server_fails(
        self, sleep_mock: AsyncMock
    ) -> None:
        statuses = iter([503, 200])

        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(next(statuses))

        http_response_model = await build_http_client(answer).send_request(
            HttpMethod.GET, RESOURCE_URL
        )

        assert http_response_model.status_code == 200
        sleep_mock.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_send_request_retries_get_when_it_times_out(self) -> None:
        outcomes = iter([httpx.ReadTimeout("slow"), httpx.Response(200)])

        def answer(request: httpx.Request) -> httpx.Response:
            outcome = next(outcomes)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        http_response_model = await build_http_client(answer).send_request(
            HttpMethod.GET, RESOURCE_URL
        )

        assert http_response_model.status_code == 200

    @pytest.mark.asyncio
    async def test_send_request_logs_a_retried_timeout_in_one_line(self) -> None:
        outcomes = iter([httpx.ReadTimeout("slow"), httpx.Response(200)])

        def answer(request: httpx.Request) -> httpx.Response:
            outcome = next(outcomes)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with patch(LOGGER_PATH, MagicMock()) as logger_mock:
            await build_http_client(answer).send_request(HttpMethod.GET, RESOURCE_URL)

        (timeout_line,) = logger_mock.warning.call_args_list
        assert timeout_line.args[1:5] == ("GET", RESOURCE_URL, 1, HTTP_MAX_ATTEMPTS)
        assert isinstance(timeout_line.args[5], httpx.ReadTimeout)
        logger_mock.exception.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_request_raises_external_request_failed_without_retrying_post(
        self,
    ) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(503)

        with pytest.raises(AppException) as error:
            await build_http_client(answer).send_request(
                HttpMethod.POST, RESOURCE_URL, json_body={"name": "first"}
            )

        assert error.value.error_code == AppErrorCode.EXTERNAL_REQUEST_FAILED
        assert error.value.details == [
            {"method": "POST", "url": RESOURCE_URL, "status_code": 503}
        ]
        assert len(sent_requests) == 1

    @pytest.mark.asyncio
    async def test_send_request_logs_the_size_of_a_refused_answer_not_its_body(
        self,
    ) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, text="<html>Just a moment...</html>")

        with (
            patch(LOGGER_PATH, MagicMock()) as logger_mock,
            pytest.raises(AppException),
        ):
            await build_http_client(answer).send_request(
                HttpMethod.POST, RESOURCE_URL, json_body={}
            )

        logger_mock.error.assert_called_once_with(
            "Request {} {} answered {} with {} bytes", "POST", RESOURCE_URL, 403, 29
        )

    @pytest.mark.asyncio
    async def test_send_request_retries_idempotent_post_until_attempts_run_out(
        self,
    ) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(503)

        with pytest.raises(AppException) as error:
            await build_http_client(answer).send_request(
                HttpMethod.POST, RESOURCE_URL, json_body={}, is_idempotent=True
            )

        assert error.value.error_code == AppErrorCode.EXTERNAL_REQUEST_FAILED
        assert len(sent_requests) == HTTP_MAX_ATTEMPTS

    @pytest.mark.asyncio
    async def test_send_request_raises_external_request_unauthorized_on_401(
        self,
    ) -> None:
        with pytest.raises(AppException) as error:
            await build_http_client(lambda request: httpx.Response(401)).send_request(
                HttpMethod.GET, RESOURCE_URL
            )

        assert error.value.error_code == AppErrorCode.EXTERNAL_REQUEST_UNAUTHORIZED

    @pytest.mark.asyncio
    async def test_send_request_returns_answer_when_status_is_accepted(self) -> None:
        http_response_model = await build_http_client(
            lambda request: httpx.Response(404)
        ).send_request(HttpMethod.GET, RESOURCE_URL, accepted_status_codes=(404,))

        assert http_response_model.status_code == 404

    @pytest.mark.asyncio
    async def test_send_request_raises_external_service_unreachable_when_connect_fails(
        self,
    ) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        with pytest.raises(AppException) as error:
            await build_http_client(answer).send_request(HttpMethod.GET, RESOURCE_URL)

        assert error.value.error_code == AppErrorCode.EXTERNAL_SERVICE_UNREACHABLE
        assert error.value.details == [{"method": "GET", "url": RESOURCE_URL}]

    @pytest.mark.asyncio
    async def test_send_request_logs_a_failed_connection_in_one_line(self) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        with (
            patch(LOGGER_PATH, MagicMock()) as logger_mock,
            pytest.raises(AppException),
        ):
            await build_http_client(answer).send_request(HttpMethod.GET, RESOURCE_URL)

        (failure_line,) = logger_mock.error.call_args_list
        assert failure_line.args[1:3] == ("GET", RESOURCE_URL)
        assert isinstance(failure_line.args[3], httpx.ConnectError)
        logger_mock.exception.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_request_raises_external_request_failed_when_url_is_invalid(
        self,
    ) -> None:
        with pytest.raises(AppException) as error:
            await build_http_client(lambda request: httpx.Response(200)).send_request(
                HttpMethod.GET, "http://api.example.test:port/resources"
            )

        assert error.value.error_code == AppErrorCode.EXTERNAL_REQUEST_FAILED

    @pytest.mark.asyncio
    async def test_send_request_raises_external_request_failed_when_reads_time_out(
        self,
    ) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow")

        with pytest.raises(AppException) as error:
            await build_http_client(answer).send_request(HttpMethod.GET, RESOURCE_URL)

        assert error.value.error_code == AppErrorCode.EXTERNAL_REQUEST_FAILED

    @pytest.mark.asyncio
    async def test_close_closes_the_connections(self) -> None:
        http_client = build_http_client(lambda request: httpx.Response(200))

        with patch.object(
            httpx.AsyncClient, "aclose", new_callable=AsyncMock
        ) as aclose_mock:
            await http_client.close()

        aclose_mock.assert_awaited_once()

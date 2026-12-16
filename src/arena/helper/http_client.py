import asyncio
from collections.abc import Callable, Collection, Mapping
from functools import partial
from typing import Any, NoReturn

import httpx
from pydantic import SecretStr

from arena.config.logging import get_logger
from arena.config.settings import HttpClientSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.http import HttpMethod, HttpResponseModel

logger = get_logger(__name__)

HTTP_JSON_CONTENT_TYPE = "application/json"
HTTP_AUTHORIZATION_HEADER = "Authorization"
HTTP_BEARER_PREFIX = "Bearer "
HTTP_MAX_ATTEMPTS = 3
HTTP_RETRY_BACKOFF_SECONDS = 2.0
HTTP_UNREACHABLE_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)
# InvalidURL (e.g. a misconfigured base URL) is not an HTTPError.
HTTP_REQUEST_ERRORS = (httpx.HTTPError, httpx.InvalidURL)


class HttpClient:
    """
    The one outbound HTTP client, shared by every integration; created once at
    startup and closed at shutdown.

    A GET, or a request the caller marks idempotent, that times out or answers 429
    or 5xx is sent again, up to HTTP_MAX_ATTEMPTS times with a growing pause; other
    requests are sent once, since repeating a POST can apply it twice.
    """

    def __init__(
        self,
        http_client_settings: HttpClientSettings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """
        :param http_client_settings: Default timeout
        :param transport: Transport to send through instead of the network; tests
            pass an `httpx.MockTransport`
        """
        # HTTPS certificates are checked against the public certificate authorities.
        self._client = httpx.AsyncClient(
            timeout=http_client_settings.timeout_seconds, transport=transport
        )

    async def send_request(
        self,
        http_method: HttpMethod,
        url: str,
        headers: Mapping[str, str] | None = None,
        bearer_token: SecretStr | None = None,
        query_params: Mapping[str, str | int] | None = None,
        json_body: Any = None,
        form_data: Mapping[str, str] | None = None,
        content: str | bytes | None = None,
        timeout_seconds: float | None = None,
        accepted_status_codes: Collection[int] = (),
        is_idempotent: bool = False,
    ) -> HttpResponseModel:
        """
        Send one HTTP request and return its answer; it is retried as the class says.

        :param http_method: HTTP method of the request
        :param url: Full URL to call
        :param headers: Extra request headers
        :param bearer_token: Token sent as `Authorization: Bearer`
        :param query_params: Query string parameters
        :param json_body: Body sent as JSON
        :param form_data: Body sent as form fields
        :param content: Raw body
        :param timeout_seconds: Timeout of this request instead of the default
        :param accepted_status_codes: Non-2xx statuses returned instead of raised,
            e.g. 404 when the caller handles a missing resource
        :param is_idempotent: Whether sending the request twice is safe, so a
            non-GET request is retried too (e.g. a model call)
        :return: The answer's status, headers and body
        :raises AppException: EXTERNAL_REQUEST_UNAUTHORIZED when the answer is 401;
            EXTERNAL_SERVICE_UNREACHABLE when no connection can be made;
            EXTERNAL_REQUEST_FAILED when the request fails otherwise or the answer
            is neither 2xx nor accepted
        """
        build_request = partial(
            self._client.build_request,
            http_method.value,
            url,
            headers=self._build_headers(headers, bearer_token),
            params=query_params,
            json=json_body,
            data=form_data,
            content=content,
            timeout=(
                timeout_seconds
                if timeout_seconds is not None
                else httpx.USE_CLIENT_DEFAULT
            ),
        )
        attempts = (
            HTTP_MAX_ATTEMPTS if http_method is HttpMethod.GET or is_idempotent else 1
        )
        try:
            response = await self._send_with_retries(
                http_method, url, build_request, attempts
            )
        except HTTP_REQUEST_ERRORS as error:
            self._raise_request_failed(http_method, url, error)
        self._raise_when_status_not_accepted(
            http_method, url, response, accepted_status_codes
        )
        return HttpResponseModel(
            status_code=response.status_code,
            headers=dict(response.headers),
            content=response.content,
            text=response.text,
            json_body=self._parse_json_body(response),
        )

    async def close(self) -> None:
        """
        Close the connections the client holds.
        """
        await self._client.aclose()

    async def _send_with_retries(
        self,
        http_method: HttpMethod,
        url: str,
        build_request: Callable[[], httpx.Request],
        attempts: int,
    ) -> httpx.Response:
        """
        Send a request; send it again while it times out or answers 429 or 5xx.

        Whatever the last attempt gets, an answer or an error, is final.

        :param http_method: Method, for the logs
        :param url: URL, for the logs
        :param build_request: Builds a fresh request for each attempt
        :param attempts: How many times the request may be sent
        :return: The last answer, whatever its status
        :raises httpx.HTTPError: When the last attempt gets no answer
        """
        for attempt in range(1, attempts):
            try:
                response = await self._client.send(build_request())
            except httpx.TimeoutException as error:
                # The library's traceback adds nothing to the error's type and text.
                logger.warning(
                    "Request {} {} timed out, attempt {} of {}: {!r}",
                    http_method.value,
                    url,
                    attempt,
                    attempts,
                    error,
                )
            else:
                if not self._is_retryable_status(response):
                    return response
                logger.warning(
                    "Request {} {} answered {}, attempt {} of {}",
                    http_method.value,
                    url,
                    response.status_code,
                    attempt,
                    attempts,
                )
            await asyncio.sleep(HTTP_RETRY_BACKOFF_SECONDS * attempt)
        return await self._client.send(build_request())

    @staticmethod
    def _is_retryable_status(response: httpx.Response) -> bool:
        """
        Tell whether a new attempt can get a better answer: the server asked to slow
        down (429) or failed on its side (5xx).
        """
        return (
            response.status_code == httpx.codes.TOO_MANY_REQUESTS
            or response.is_server_error
        )

    @staticmethod
    def _build_headers(
        headers: Mapping[str, str] | None, bearer_token: SecretStr | None
    ) -> dict[str, str]:
        """
        Return the request headers, with the bearer token when one is given.
        """
        request_headers = dict(headers or {})
        if bearer_token is not None:
            request_headers[HTTP_AUTHORIZATION_HEADER] = (
                f"{HTTP_BEARER_PREFIX}{bearer_token.get_secret_value()}"
            )
        return request_headers

    @staticmethod
    def _raise_request_failed(
        http_method: HttpMethod, url: str, error: httpx.HTTPError | httpx.InvalidURL
    ) -> NoReturn:
        """
        Raise the error of a request that got no usable answer.

        A refused connection or a connect timeout means the server can't be reached
        (it isn't running, VPN, DNS, TLS); a read timeout means it was reached but
        didn't answer.

        :raises AppException: EXTERNAL_SERVICE_UNREACHABLE when no connection could
            be made; EXTERNAL_REQUEST_FAILED otherwise
        """
        # The library's traceback adds nothing to the error's type and text.
        logger.error("Request {} {} failed: {!r}", http_method.value, url, error)
        error_code = (
            AppErrorCode.EXTERNAL_SERVICE_UNREACHABLE
            if isinstance(error, HTTP_UNREACHABLE_ERRORS)
            else AppErrorCode.EXTERNAL_REQUEST_FAILED
        )
        raise AppException(
            error_code, details=[{"method": http_method.value, "url": url}]
        ) from error

    @staticmethod
    def _raise_when_status_not_accepted(
        http_method: HttpMethod,
        url: str,
        response: httpx.Response,
        accepted_status_codes: Collection[int],
    ) -> None:
        """
        Raise, with the status, when the answer is neither 2xx nor accepted.

        :raises AppException: EXTERNAL_REQUEST_UNAUTHORIZED on 401, since the same
            credentials can't succeed later; EXTERNAL_REQUEST_FAILED otherwise
        """
        if response.is_success or response.status_code in accepted_status_codes:
            return
        logger.error(
            "Request {} {} answered {} with {} bytes",
            http_method.value,
            url,
            response.status_code,
            len(response.content),
        )
        error_code = (
            AppErrorCode.EXTERNAL_REQUEST_UNAUTHORIZED
            if response.status_code == httpx.codes.UNAUTHORIZED
            else AppErrorCode.EXTERNAL_REQUEST_FAILED
        )
        raise AppException(
            error_code,
            details=[
                {
                    "method": http_method.value,
                    "url": url,
                    "status_code": response.status_code,
                }
            ],
        )

    @staticmethod
    def _parse_json_body(response: httpx.Response) -> Any:
        """
        Return the body parsed as JSON; None when it isn't JSON.
        """
        if HTTP_JSON_CONTENT_TYPE not in response.headers.get("content-type", ""):
            return None
        try:
            return response.json()
        except ValueError:
            logger.exception("Answer of {} is not valid JSON", response.url)
            return None

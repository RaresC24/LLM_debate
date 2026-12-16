import pytest
from pydantic import SecretStr

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.services.write_token import WriteTokenService

NOW = 1_800_000_000.0
SCOPE = ("debate-1", "t1-c1")


def build_service(
    secret: str | None = "test-secret", now: float = NOW
) -> WriteTokenService:
    return WriteTokenService(
        SecretStr(secret) if secret is not None else None,
        ttl_seconds=600,
        clock=lambda: now,
    )


def assert_refused(
    service: WriteTokenService, token: str | None, tool: str, scope: tuple[str, ...]
) -> str:
    with pytest.raises(AppException) as error:
        service.verify(token, tool, scope)
    assert error.value.error_code == AppErrorCode.WRITE_TOKEN_INVALID
    assert error.value.details is not None
    return error.value.details[0]["reason"]


class TestWriteTokenService:
    def test_a_token_is_valid_for_the_write_it_was_signed_for(self) -> None:
        service = build_service()

        service.verify(service.mint("ledger_add", SCOPE), "ledger_add", SCOPE)

    def test_a_token_is_refused_for_another_claim(self) -> None:
        service = build_service()
        token = service.mint("ledger_add", SCOPE)

        reason = assert_refused(service, token, "ledger_add", ("debate-1", "t1-c2"))

        assert reason == "not signed for this write"

    def test_a_token_is_refused_for_another_tool(self) -> None:
        service = build_service()

        assert_refused(
            service, service.mint("ledger_add", SCOPE), "ledger_update", SCOPE
        )

    def test_a_token_signed_with_another_secret_is_refused(self) -> None:
        token = build_service(secret="other-secret").mint("ledger_add", SCOPE)

        assert_refused(build_service(), token, "ledger_add", SCOPE)

    def test_an_expired_token_is_refused(self) -> None:
        token = build_service().mint("ledger_add", SCOPE)

        reason = assert_refused(
            build_service(now=NOW + 601), token, "ledger_add", SCOPE
        )

        assert reason == "expired"

    def test_a_token_with_a_changed_expiry_is_refused(self) -> None:
        service = build_service()
        _, signature = service.mint("ledger_add", SCOPE).split(".")

        assert_refused(service, f"{int(NOW) + 99_999}.{signature}", "ledger_add", SCOPE)

    @pytest.mark.parametrize(
        ("token", "reason"), [(None, "missing"), ("", "missing"), ("abc", "malformed")]
    )
    def test_a_missing_or_malformed_token_is_refused(
        self, token: str | None, reason: str
    ) -> None:
        assert assert_refused(build_service(), token, "ledger_add", SCOPE) == reason

    def test_without_a_secret_no_token_is_minted_or_accepted(self) -> None:
        service = build_service(secret=None)

        with pytest.raises(AppException):
            service.mint("ledger_add", SCOPE)
        reason = assert_refused(service, "1900000000.abc", "ledger_add", SCOPE)
        assert reason == "the server has no write-token secret"

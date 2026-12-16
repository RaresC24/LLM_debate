import hashlib
import hmac
import time
from collections.abc import Callable, Sequence
from typing import NoReturn

from pydantic import SecretStr

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException

WRITE_TOKEN_SEPARATOR = "."


class WriteTokenService:
    """
    Signs and checks write tokens: an HMAC over one tool, the exact values the write
    targets and an expiry time. The orchestrator signs a token for each write it
    approves; a model never sees the secret, so it can't forge one, even when a web
    page tells it to.
    """

    def __init__(
        self,
        secret: SecretStr | None,
        ttl_seconds: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """
        :param secret: Shared signing secret; None refuses every write
        :param ttl_seconds: How long a new token stays valid
        :param clock: Current Unix time; tests pass a fixed one
        """
        self._secret = secret
        self._ttl_seconds = ttl_seconds
        self._clock = clock

    def mint(self, tool: str, scope: Sequence[str]) -> str:
        """
        Sign a token for one write.

        :param tool: The write tool, e.g. "ledger_add"
        :param scope: The values the write targets, e.g. (debate_id, claim_id)
        :return: The token: "<expiry>.<signature>"
        :raises AppException: WRITE_TOKEN_INVALID when no secret is set
        """
        expires_at = int(self._clock()) + self._ttl_seconds
        return (
            f"{expires_at}{WRITE_TOKEN_SEPARATOR}{self._sign(tool, scope, expires_at)}"
        )

    def verify(self, token: str | None, tool: str, scope: Sequence[str]) -> None:
        """
        Accept a token only when it was signed for this tool and these values, and
        hasn't expired.

        :param token: The token sent with the call
        :param tool: The write tool called
        :param scope: The values the call targets
        :raises AppException: WRITE_TOKEN_INVALID otherwise, with the reason
        """
        if not token:
            self._refuse(tool, "missing")
        expiry_text, _, signature = str(token).partition(WRITE_TOKEN_SEPARATOR)
        if not expiry_text.isdigit() or not signature:
            self._refuse(tool, "malformed")
        expires_at = int(expiry_text)
        expected_signature = self._sign(tool, scope, expires_at)
        if not hmac.compare_digest(signature, expected_signature):
            self._refuse(tool, "not signed for this write")
        if expires_at < self._clock():
            self._refuse(tool, "expired")

    def _sign(self, tool: str, scope: Sequence[str], expires_at: int) -> str:
        if self._secret is None:
            self._refuse(tool, "the server has no write-token secret")
        message = "\n".join((tool, *scope, str(expires_at)))
        return hmac.new(
            self._secret.get_secret_value().encode(), message.encode(), hashlib.sha256
        ).hexdigest()

    @staticmethod
    def _refuse(tool: str, reason: str) -> NoReturn:
        raise AppException(
            AppErrorCode.WRITE_TOKEN_INVALID, details=[{"tool": tool, "reason": reason}]
        )

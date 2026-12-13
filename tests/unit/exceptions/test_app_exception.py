from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException


class TestAppException:
    def test_carries_the_code_details_and_message(self) -> None:
        app_exception = AppException(
            AppErrorCode.LLM_OUTPUT_INVALID, details=[{"model": "llama"}]
        )

        assert app_exception.error_code is AppErrorCode.LLM_OUTPUT_INVALID
        assert app_exception.details == [{"model": "llama"}]
        assert str(app_exception) == AppErrorCode.LLM_OUTPUT_INVALID.message

    def test_has_no_details_by_default(self) -> None:
        assert AppException(AppErrorCode.INTERNAL_ERROR).details is None

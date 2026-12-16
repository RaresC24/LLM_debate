from arena.exceptions.app_error_code import AppErrorCode

ERROR_CODE_BLOCK_SIZE = 1000
ERROR_CODE_BLOCKS = {
    10000,
    11000,
    12000,
    13000,
    14000,
    15000,
    16000,
    17000,
    18000,
    19000,
    20000,
}


class TestAppErrorCode:
    def test_codes_are_unique(self) -> None:
        codes = [app_error_code.code for app_error_code in AppErrorCode]

        assert len(codes) == len(set(codes))

    def test_codes_belong_to_a_known_block(self) -> None:
        for app_error_code in AppErrorCode:
            block = app_error_code.code // ERROR_CODE_BLOCK_SIZE * ERROR_CODE_BLOCK_SIZE
            assert block in ERROR_CODE_BLOCKS, app_error_code.name

    def test_messages_are_one_sentence(self) -> None:
        for app_error_code in AppErrorCode:
            assert app_error_code.message.endswith("."), app_error_code.name

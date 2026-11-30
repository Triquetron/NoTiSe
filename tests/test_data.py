import pytest
#
#
# def test_code_is_tested():
#     assert False
def test_package_imports():
    import notise

    assert notise.config.PROJ_ROOT.exists()

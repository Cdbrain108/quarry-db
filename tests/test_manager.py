import pytest

from db.manager import clean_identifier, create_database, database_exists, list_databases, trash_database


@pytest.mark.parametrize("text", ["../x", "x/y", "x\\y", "", "1school", "sqlite_demo", "x" * 41, "café"])
def test_bad_identifier(text):
    with pytest.raises(ValueError):
        clean_identifier(text)


def test_create_list_and_trash(workspace):
    assert clean_identifier("  Retail Shop  ") == "retail_shop"
    path = create_database("Retail Shop")
    assert database_exists("retail_shop") and list_databases() == ["retail_shop"]
    with pytest.raises(FileExistsError):
        create_database("retail_shop")
    trashed = trash_database("retail_shop")
    assert trashed.parent == workspace / ".trash" and trashed.is_file()
    assert not path.exists() and not list_databases()

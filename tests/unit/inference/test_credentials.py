import base64
from pathlib import Path

import pytest

from core.errors import ConfigError
from inference.credentials import load_credentials

_SAMPLE = "s3cr=t:pass"


def _env_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_credentials_are_read_from_the_env_file(tmp_path: Path) -> None:
    path = _env_file(
        tmp_path,
        f"# DS API\n\nexport DS_API_USERNAME=team\nDS_API_PASSWORD='{_SAMPLE}'\nOTHER=1\n",
    )
    credentials = load_credentials(path, {})
    assert credentials is not None
    assert credentials.username == "team"
    expected = base64.b64encode(f"team:{_SAMPLE}".encode()).decode()
    assert credentials.header() == f"Basic {expected}"
    assert _SAMPLE not in repr(credentials)


def test_the_environment_overrides_the_env_file(tmp_path: Path) -> None:
    path = _env_file(tmp_path, "DS_API_USERNAME=file\nDS_API_PASSWORD=file\n")
    credentials = load_credentials(path, {"DS_API_USERNAME": "env", "DS_API_PASSWORD": "env"})
    assert credentials is not None
    assert credentials.username == "env"


def test_no_credentials_means_no_authorization(tmp_path: Path) -> None:
    assert load_credentials(tmp_path / "absent.env", {}) is None


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("DS_API_USERNAME=team\n", "both"),
        ('DS_API_PASSWORD="x"\n', "both"),
        ("DS_API_USERNAME=a:b\nDS_API_PASSWORD=x\n", "colon"),
        ("DS_API_USERNAME=team\nnot a pair\n", "line 2"),
    ],
)
def test_incomplete_or_malformed_credentials_are_rejected(
    tmp_path: Path, text: str, message: str
) -> None:
    with pytest.raises(ConfigError, match=message) as caught:
        load_credentials(_env_file(tmp_path, text), {})
    assert _SAMPLE not in str(caught.value)

import base64
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from pydantic import Field, SecretStr

from core.errors import ConfigError
from core.frozen import FrozenModel

USERNAME_VARIABLE: Final = "DS_API_USERNAME"
PASSWORD_VARIABLE: Final = "DS_API_PASSWORD"  # noqa: S105 - a variable name, not a secret
DEFAULT_ENV_FILE: Final = Path(".env")


class BasicCredentials(FrozenModel):
    username: str = Field(min_length=1, pattern=r"^[^:]*$")
    password: SecretStr

    def header(self) -> str:
        pair = f"{self.username}:{self.password.get_secret_value()}".encode()
        return "Basic " + base64.b64encode(pair).decode("ascii")


def load_credentials(env_file: Path, environ: Mapping[str, str]) -> BasicCredentials | None:
    """DS API login and password, from the environment first and then from ``env_file``.

    Neither set means the API is called without authorization; only one set is an error.
    """
    values = {**_read_env_file(env_file), **environ}
    username, password = values.get(USERNAME_VARIABLE), values.get(PASSWORD_VARIABLE)
    if not username and not password:
        return None
    if not username or not password:
        raise ConfigError(f"set both {USERNAME_VARIABLE} and {PASSWORD_VARIABLE}, or neither")
    if ":" in username:
        raise ConfigError(f"{USERNAME_VARIABLE} must not contain a colon")
    return BasicCredentials(username=username, password=SecretStr(password))


def _read_env_file(path: Path) -> dict[str, str]:
    """``KEY=value`` lines; blank lines, ``#`` comments and an ``export`` prefix are allowed."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.removeprefix("export ").partition("=")
        if not separator or not key.strip():
            raise ConfigError(f"{path}: line {number} is not KEY=value")  # never echo the value
        values[key.strip()] = _unquote(value.strip())
    return values


def _unquote(value: str) -> str:
    quoted = len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}  # noqa: PLR2004
    return value[1:-1] if quoted else value

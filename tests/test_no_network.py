import socket

import pytest
from pytest_socket import SocketConnectBlockedError


def test_tests_cannot_reach_the_internet():
    """Guards the --allow-hosts setting in pyproject.toml, which keeps real model calls out."""
    with socket.socket() as connection:
        connection.settimeout(1)
        with pytest.raises(SocketConnectBlockedError):
            connection.connect(("192.0.2.1", 443))

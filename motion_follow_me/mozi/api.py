"""Loopback HTTP for mode changes and explicitly selected compatibility mode."""
from http.client import HTTPConnection
import json
from ..config import timing as tm


def api(endpoint, body=None):
    timeout = tm.COMMAND_TIMEOUT if endpoint == 'command' else tm.HTTP_TIMEOUT
    conn = HTTPConnection('127.0.0.1', 1024, timeout=timeout)
    try:
        data = None if body is None else json.dumps(body, allow_nan=False)
        # Older Mozi servers ignore the optional query and return the full status.
        path = '/api/status?follow=1' if endpoint == 'status' and body is None else '/api/' + endpoint
        conn.request('GET' if body is None else 'POST', path, data,
                     {'Content-Type': 'application/json'})
        response = conn.getresponse()
        result = json.load(response)
        if response.status != 200:
            raise RuntimeError(f"{endpoint}: {result.get('detail', response.status)}")
        return result
    finally:
        conn.close()

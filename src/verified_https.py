"""Build HTTPS openers with verified certificates on desktop and Android."""

import ssl
from urllib.request import HTTPSHandler, build_opener

import certifi


def verified_opener(*handlers):
    try:
        context = ssl.create_default_context()
    except FileNotFoundError:
        # Android's embedded Python can refer to a missing default CA file.
        # Load the bundled CA roots directly while keeping certificate verification.
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_verify_locations(cadata=certifi.contents())
    return build_opener(*handlers, HTTPSHandler(context=context))

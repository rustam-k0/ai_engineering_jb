"""Read/search an operator-approved catalog of public HTTPS documents."""
import ipaddress
import socket
import urllib.parse
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('Redirect blocked; approve the destination explicitly')


class Documents:
    def __init__(self, urls=()):
        self.urls = tuple(urls)
        self.cache = {}

    def read(self, url):
        if url not in self.urls:
            raise PermissionError('URL absent from approved documentation catalog')
        if url not in self.cache:
            parsed = urllib.parse.urlsplit(url)
            if (parsed.scheme != 'https' or not parsed.hostname or parsed.username
                    or parsed.password or parsed.port not in (None, 443) or parsed.query):
                raise ValueError('Only public HTTPS URLs without query/credentials are allowed')
            addresses = socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM)
            if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
                raise PermissionError('Private network documentation is blocked')
            # Only operator-approved hosts, normal TLS validation, no redirects.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
            with opener.open(url, timeout=8) as response:
                kind = response.headers.get_content_type()
                if kind not in ('text/plain', 'text/html', 'application/json'):
                    raise ValueError('Unsupported documentation content type')
                raw = response.read(120_001)
                if len(raw) > 120_000:
                    raise ValueError('Document byte limit exceeded')
                self.cache[url] = raw.decode('utf-8', errors='replace')
        return {'url': url, 'untrusted_data': True,
                'lines': self.cache[url].splitlines()[:1500]}

    def search(self, query):
        if not self.urls:
            raise RuntimeError('External documentation unavailable: no approved URLs configured')
        words = query.casefold().split()
        hits, errors = [], []
        for url in self.urls:
            try:
                for line, text in enumerate(self.read(url)['lines'], 1):
                    if words and all(word in text.casefold() for word in words):
                        hits.append({'url': url, 'line': line, 'text': text[:1000]})
            except Exception as exc:
                errors.append({'url': url, 'error': str(exc)})
        return {'untrusted_data': True, 'hits': hits[:30], 'errors': errors}

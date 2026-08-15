from urllib.parse import urlparse

def extract_features(url):
    parsed = urlparse(url)

    features = {
        'url_length': len(url),
        'num_dots': url.count('.'),
        'num_hyphens': url.count('-'),
        'has_https': 1 if parsed.scheme == 'https' else 0,
        'num_slashes': url.count('/'),
        'num_digits': sum(c.isdigit() for c in url)
    }

    return list(features.values())
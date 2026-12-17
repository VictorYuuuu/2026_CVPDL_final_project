"""A8: re-encoding is a proxy; it cannot establish generation termination."""


def truncation_proxy(response, tokenizer, limit):
    if limit < 5:
        raise ValueError('Token limit must be at least 5')
    length = len(tokenizer.encode(response, add_special_tokens=False))
    return {'reencoded_length': length, 'limit': limit, 'near_limit_proxy': length >= limit - 5}

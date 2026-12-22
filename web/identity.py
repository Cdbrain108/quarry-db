"""Firebase ID-token authentication for the shared API; no identity assertions from caller headers."""
import hashlib

import jwt
from fastapi import HTTPException

import config


KEYS = jwt.PyJWKClient('https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com',
                       timeout=2, lifespan=300)


def verified_owner(authorization: str) -> str:
    scheme, _, token = authorization.partition(' ')
    if scheme.lower() != 'bearer' or not token or len(token) > 16384:
        raise HTTPException(401, 'A Firebase ID token is required.')
    project = config.get_setting('QUARRY_FIREBASE_PROJECT_ID')
    if not project:
        raise HTTPException(503, 'Shared authentication is not configured.')
    issuer = f'https://securetoken.google.com/{project}'
    try:
        header = jwt.get_unverified_header(token)
        if header.get('alg') != 'RS256' or not header.get('kid'):
            raise jwt.InvalidTokenError()
        key = KEYS.get_signing_key(header['kid']).key
        claims = jwt.decode(token, key, algorithms=['RS256'], issuer=issuer, audience=project,
                            options={'require': ['iss', 'aud', 'iat', 'exp', 'sub', 'auth_time'], 'strict_aud': True})
        subject = claims['sub']
        if not isinstance(subject, str) or not 1 <= len(subject) <= 128 or not isinstance(claims['auth_time'], int) or claims['auth_time'] > claims['iat']:
            raise jwt.InvalidTokenError()
        provider = (claims.get('firebase') or {}).get('sign_in_provider') if isinstance(claims.get('firebase'), dict) else None
        if provider and provider != 'google.com' and config.get_setting('QUARRY_GOOGLE_ONLY_CHATS', '1') != '0':
            raise HTTPException(403, 'Sign in with a Google account to save and access chat history.')
    except jwt.PyJWKClientConnectionError:
        raise HTTPException(503, 'Identity verification is temporarily unavailable.') from None
    except (jwt.PyJWTError, TypeError, ValueError):
        raise HTTPException(401, 'Invalid or expired Firebase ID token.') from None
    return hashlib.sha256(f'{issuer}\0{subject}'.encode()).hexdigest()

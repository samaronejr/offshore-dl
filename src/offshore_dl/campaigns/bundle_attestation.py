"""Offline bundle attestation against reviewed Google OIDC key bytes.

The bundled JWKS is retained evidence, never a trust source. Signature
verification uses only the matching RSA key loaded from ``anchor_path``. Token
time is evaluated at the retained ``fetch_utc`` so historical evidence remains
verifiable without consulting the current wall clock or network.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, final

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from offshore_dl.campaigns.execution_provenance import (
    ProvenanceBindingError,
    strict_json_loads,
)

ANCHOR_SCHEMA: Final = "offshore_dl.google_oidc_pinned_jwks"
ANCHOR_SCHEMA_VERSION: Final = 1
ATTESTATION_SCHEMA: Final = "offshore_dl.bundle_attestation"
ATTESTATION_SCHEMA_VERSION: Final = 1
GOOGLE_ISSUER: Final = "https://accounts.google.com"
GOOGLE_JWKS_URI: Final = "https://www.googleapis.com/oauth2/v3/certs"
AUDIENCE_PREFIX: Final = "urn:offshore-dl:rrv1:"

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_BASE64URL = re.compile(r"^[A-Za-z0-9_-]+$")
_ANCHOR_KEYS = {"schema", "schema_version", "provenance", "keys"}
_PROVENANCE_KEYS = {
    "issuer",
    "jwks_uri",
    "fetch_utc",
    "http_response",
    "retrieval",
    "replay_disclosure",
}
_HTTP_RESPONSE_KEYS = {
    "status",
    "final_url",
    "date",
    "cache_control",
    "age",
    "expires",
    "etag",
    "content_type",
}
_RETRIEVAL_KEYS = {
    "parallel_web_skill_loaded",
    "parallel_cli_version",
    "parallel_cli_status",
    "fallback",
}
_JWK_REQUIRED_KEYS = {"kid", "kty", "n", "e"}
_JWK_ALLOWED_KEYS = _JWK_REQUIRED_KEYS | {"use", "alg"}
_ATTESTATION_KEYS = {
    "schema",
    "schema_version",
    "audience_payload",
    "audience",
    "raw_token",
    "fetch_utc",
    "bundled_jwks",
    "replay_disclosure",
}
_AUDIENCE_FIELDS = {
    "campaign_id",
    "attempt_id",
    "manifest_sha256",
    "core_hash_manifest_sha256",
    "execution_receipt_sha256",
    "validator_receipt_sha256",
    "smoke_validator_detail_sha256",
}
_BUNDLE_DIGEST_PATHS: Final = {
    "core_hash_manifest_sha256": "core-hash-manifest.json",
    "execution_receipt_sha256": "receipts/execution.json",
    "validator_receipt_sha256": "receipts/validator.json",
    "smoke_validator_detail_sha256": "receipts/smoke-validator-detail.json",
}
_CONTRACT_CLAIMS: Final = {
    "project_id": "plexiform-notch-505916-n0",
    "zone": "us-central1-a",
    "instance_name": "vps-offshoredl",
    "instance_id": "7443716177155138345",
}


@final
class BundleAttestationError(Exception):
    pass


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _read_required(path: Path, *, label: str) -> bytes:
    try:
        content = path.read_bytes()
    except OSError as error:
        raise BundleAttestationError(f"{label} is missing") from error
    if not content:
        raise BundleAttestationError(f"{label} is empty")
    return content


def _strict_object(content: bytes, *, label: str) -> dict[str, Any]:
    try:
        text = content.decode("utf-8", errors="strict")
        payload = strict_json_loads(text)
    except (UnicodeDecodeError, ProvenanceBindingError) as error:
        raise BundleAttestationError(f"{label} is not strict JSON") from error
    if not isinstance(payload, dict):
        raise BundleAttestationError(f"{label} must be a JSON object")
    return payload


def _read_object(path: Path, *, label: str) -> dict[str, Any]:
    return _strict_object(_read_required(path, label=label), label=label)


def _parse_utc(value: object, *, label: str) -> datetime:
    if not isinstance(value, str):
        raise BundleAttestationError(f"{label} must be a UTC timestamp")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc  # noqa: UP017 - VM host supports Python 3.10
        )
    except ValueError as error:
        raise BundleAttestationError(f"{label} must be a UTC timestamp") from error
    if parsed.strftime("%Y-%m-%dT%H:%M:%SZ") != value:
        raise BundleAttestationError(f"{label} must be canonical UTC")
    return parsed


def _b64url_decode(value: object, *, label: str) -> bytes:
    if not isinstance(value, str) or not value or _BASE64URL.fullmatch(value) is None:
        raise BundleAttestationError(f"{label} is not strict base64url")
    try:
        decoded = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    except (ValueError, binascii.Error) as error:
        raise BundleAttestationError(f"{label} is not strict base64url") from error
    canonical = base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii")
    if not decoded or canonical != value:
        raise BundleAttestationError(f"{label} is not canonical base64url")
    return decoded


def _validate_jwk(value: object, *, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise BundleAttestationError(f"{label} must be an object")
    if not _JWK_REQUIRED_KEYS.issubset(value) or not set(value).issubset(
        _JWK_ALLOWED_KEYS
    ):
        raise BundleAttestationError(f"{label} field set is invalid")
    kid = value.get("kid")
    if not isinstance(kid, str) or not kid:
        raise BundleAttestationError(f"{label} kid is invalid")
    if value.get("kty") != "RSA":
        raise BundleAttestationError(f"{label} kty must be RSA")
    if "use" in value and value.get("use") != "sig":
        raise BundleAttestationError(f"{label} use must be sig")
    if "alg" in value and value.get("alg") != "RS256":
        raise BundleAttestationError(f"{label} alg must be RS256")
    _rsa_public_key(value, label=label)
    return dict(value)


def _rsa_public_key(
    jwk: Mapping[str, object], *, label: str
) -> rsa.RSAPublicKey:
    modulus = int.from_bytes(_b64url_decode(jwk.get("n"), label=f"{label}.n"), "big")
    exponent = int.from_bytes(_b64url_decode(jwk.get("e"), label=f"{label}.e"), "big")
    try:
        return rsa.RSAPublicNumbers(exponent, modulus).public_key()
    except ValueError as error:
        raise BundleAttestationError(f"{label} is not a valid RSA public key") from error


def _validate_anchor_provenance(value: object) -> None:
    if not isinstance(value, dict) or set(value) != _PROVENANCE_KEYS:
        raise BundleAttestationError("anchor provenance schema is invalid")
    if value.get("issuer") != GOOGLE_ISSUER or value.get("jwks_uri") != GOOGLE_JWKS_URI:
        raise BundleAttestationError("anchor provenance source is invalid")
    _parse_utc(value.get("fetch_utc"), label="anchor provenance fetch_utc")
    response = value.get("http_response")
    if not isinstance(response, dict) or set(response) != _HTTP_RESPONSE_KEYS:
        raise BundleAttestationError("anchor response provenance is invalid")
    if response.get("status") != 200 or response.get("final_url") != GOOGLE_JWKS_URI:
        raise BundleAttestationError("anchor response source is invalid")
    for field in ("date", "cache_control", "age", "expires", "content_type"):
        if not isinstance(response.get(field), str) or not response.get(field):
            raise BundleAttestationError(f"anchor response {field} is invalid")
    if response.get("etag") is not None and not isinstance(response.get("etag"), str):
        raise BundleAttestationError("anchor response etag is invalid")
    retrieval = value.get("retrieval")
    if not isinstance(retrieval, dict) or set(retrieval) != _RETRIEVAL_KEYS:
        raise BundleAttestationError("anchor retrieval provenance is invalid")
    if retrieval.get("parallel_web_skill_loaded") is not True or any(
        not isinstance(retrieval.get(field), str) or not retrieval.get(field)
        for field in ("parallel_cli_version", "parallel_cli_status", "fallback")
    ):
        raise BundleAttestationError("anchor retrieval provenance is invalid")
    if not isinstance(value.get("replay_disclosure"), str) or not value.get(
        "replay_disclosure"
    ):
        raise BundleAttestationError("anchor replay disclosure is invalid")


def _load_anchor(path: Path) -> dict[str, dict[str, object]]:
    payload = _read_object(path, label="pinned anchor")
    if set(payload) != _ANCHOR_KEYS:
        raise BundleAttestationError("pinned anchor field set is invalid")
    if (
        payload.get("schema") != ANCHOR_SCHEMA
        or payload.get("schema_version") != ANCHOR_SCHEMA_VERSION
    ):
        raise BundleAttestationError("pinned anchor schema is invalid")
    _validate_anchor_provenance(payload.get("provenance"))
    keys = payload.get("keys")
    if not isinstance(keys, list) or not keys:
        raise BundleAttestationError("pinned anchor keys are invalid")
    pinned: dict[str, dict[str, object]] = {}
    for index, value in enumerate(keys):
        jwk = _validate_jwk(value, label=f"pinned anchor key {index}")
        kid = str(jwk["kid"])
        if kid in pinned:
            raise BundleAttestationError("pinned anchor contains duplicate kid")
        pinned[kid] = jwk
    return pinned


def _decode_jwt_object(segment: str, *, label: str) -> dict[str, Any]:
    return _strict_object(
        _b64url_decode(segment, label=f"JWT {label} segment"), label=f"JWT {label}"
    )


def _token_parts(token: object) -> tuple[str, str, str, dict[str, Any]]:
    if not isinstance(token, str) or not token:
        raise BundleAttestationError("raw token is missing")
    parts = token.split(".")
    if len(parts) != 3 or not parts[0] or not parts[1]:
        raise BundleAttestationError("raw token is not a compact JWT")
    header = _decode_jwt_object(parts[0], label="header")
    if header.get("alg") != "RS256":
        raise BundleAttestationError("JWT alg must be exactly RS256")
    kid = header.get("kid")
    if not isinstance(kid, str) or not kid:
        raise BundleAttestationError("JWT kid is missing")
    return parts[0], parts[1], parts[2], header


def _matching_bundled_jwk(value: object, *, kid: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != {"keys"}:
        raise BundleAttestationError("bundled JWKS schema is invalid")
    keys = value.get("keys")
    if not isinstance(keys, list):
        raise BundleAttestationError("bundled JWKS keys are invalid")
    seen: set[str] = set()
    matching: list[dict[str, object]] = []
    for key in keys:
        if not isinstance(key, dict):
            raise BundleAttestationError("bundled JWKS key must be an object")
        bundled_kid = key.get("kid")
        if not isinstance(bundled_kid, str) or not bundled_kid:
            raise BundleAttestationError("bundled JWKS kid is invalid")
        if bundled_kid in seen:
            raise BundleAttestationError("bundled JWKS contains duplicate kid")
        seen.add(bundled_kid)
        if bundled_kid == kid:
            matching.append(dict(key))
    if len(matching) != 1:
        raise BundleAttestationError("bundled JWKS must contain exactly one matching kid")
    return matching[0]


def _verify_signature(
    header_segment: str,
    payload_segment: str,
    signature_segment: str,
    verification_jwk: Mapping[str, object],
) -> dict[str, Any]:
    signature = _b64url_decode(signature_segment, label="JWT signature segment")
    signing_input = f"{header_segment}.{payload_segment}".encode("ascii")
    public_key = _rsa_public_key(verification_jwk, label="pinned verification key")
    try:
        public_key.verify(signature, signing_input, padding.PKCS1v15(), hashes.SHA256())
    except InvalidSignature as error:
        raise BundleAttestationError("JWT signature is invalid for pinned key") from error
    return _decode_jwt_object(payload_segment, label="payload")


def _sha256_file(path: Path, *, label: str) -> str:
    content = _read_required(path, label=label)
    return "sha256:" + hashlib.sha256(content).hexdigest()


def _expected_audience_payload(
    bundle_dir: Path, supplied: object
) -> dict[str, str]:
    if not isinstance(supplied, dict) or set(supplied) != _AUDIENCE_FIELDS:
        raise BundleAttestationError("attestation audience payload schema is invalid")
    campaign_id = supplied.get("campaign_id")
    if not isinstance(campaign_id, str) or not campaign_id:
        raise BundleAttestationError("attestation campaign_id is invalid")
    execution_path = bundle_dir / _BUNDLE_DIGEST_PATHS["execution_receipt_sha256"]
    execution = _read_object(execution_path, label="execution receipt")
    attempt_id = execution.get("attempt_id")
    manifest_sha256 = execution.get("manifest_hash")
    if not isinstance(attempt_id, str) or not attempt_id:
        raise BundleAttestationError("execution receipt attempt_id is invalid")
    if not isinstance(manifest_sha256, str) or _SHA256.fullmatch(manifest_sha256) is None:
        raise BundleAttestationError("execution receipt manifest_hash is invalid")
    expected = {
        "campaign_id": campaign_id,
        "attempt_id": attempt_id,
        "manifest_sha256": manifest_sha256,
        **{
            field: _sha256_file(bundle_dir / relpath, label=relpath)
            for field, relpath in _BUNDLE_DIGEST_PATHS.items()
        },
    }
    if supplied != expected:
        raise BundleAttestationError("attestation audience payload does not match bundle bytes")
    return expected


def _audience(payload: Mapping[str, object]) -> str:
    return AUDIENCE_PREFIX + hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _validate_claims(
    claims: Mapping[str, object], *, audience: str, fetch_utc: datetime
) -> None:
    if claims.get("aud") != audience:
        raise BundleAttestationError("JWT audience does not match the recomputed audience")
    if claims.get("iss") != GOOGLE_ISSUER:
        raise BundleAttestationError("JWT issuer is invalid")
    google = claims.get("google")
    engine = google.get("compute_engine") if isinstance(google, Mapping) else None
    if not isinstance(engine, Mapping):
        raise BundleAttestationError("JWT compute-engine claims are missing")
    for field, expected in _CONTRACT_CLAIMS.items():
        value = engine.get(field)
        if value is None or str(value) != expected:
            raise BundleAttestationError(f"JWT identity claim {field} is invalid")
    iat = claims.get("iat")
    exp = claims.get("exp")
    if (
        not isinstance(iat, int)
        or isinstance(iat, bool)
        or not isinstance(exp, int)
        or isinstance(exp, bool)
    ):
        raise BundleAttestationError("JWT iat and exp must be integer timestamps")
    fetch_epoch = int(fetch_utc.timestamp())
    if not iat <= fetch_epoch <= exp:
        raise BundleAttestationError("JWT is not valid at retained fetch_utc")


def verify_bundle_attestation(
    bundle_dir: Path, anchor_path: Path, fetcher=None
) -> None:
    pinned_keys = _load_anchor(anchor_path)
    root = bundle_dir.resolve(strict=False)
    attestation = _read_object(
        root / "receipts" / "attestation.json", label="bundle attestation"
    )
    if set(attestation) != _ATTESTATION_KEYS:
        raise BundleAttestationError("bundle attestation field set is invalid")
    if (
        attestation.get("schema") != ATTESTATION_SCHEMA
        or attestation.get("schema_version") != ATTESTATION_SCHEMA_VERSION
    ):
        raise BundleAttestationError("bundle attestation schema is invalid")
    if not isinstance(attestation.get("replay_disclosure"), str) or not attestation.get(
        "replay_disclosure"
    ):
        raise BundleAttestationError("bundle attestation replay disclosure is invalid")

    header_segment, payload_segment, signature_segment, header = _token_parts(
        attestation.get("raw_token")
    )
    kid = str(header["kid"])
    pinned_jwk = pinned_keys.get(kid)
    if pinned_jwk is None:
        raise BundleAttestationError("JWT kid is not pinned")
    bundled_jwk = _matching_bundled_jwk(attestation.get("bundled_jwks"), kid=kid)
    verification_jwk = pinned_jwk
    if _canonical_bytes(bundled_jwk) != _canonical_bytes(verification_jwk):
        raise BundleAttestationError("bundled JWKS key does not match pinned key evidence")
    claims = _verify_signature(
        header_segment,
        payload_segment,
        signature_segment,
        verification_jwk,
    )

    audience_payload = _expected_audience_payload(
        root, attestation.get("audience_payload")
    )
    recomputed_audience = _audience(audience_payload)
    if attestation.get("audience") != recomputed_audience:
        raise BundleAttestationError("retained audience does not match recomputed audience")
    fetch_utc = _parse_utc(attestation.get("fetch_utc"), label="attestation fetch_utc")
    _validate_claims(claims, audience=recomputed_audience, fetch_utc=fetch_utc)
    _ = fetcher


__all__ = ["BundleAttestationError", "verify_bundle_attestation"]

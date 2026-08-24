from __future__ import annotations

import base64
import hashlib
import hmac
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from offshore_dl.campaigns.bundle_attestation import (
    BundleAttestationError,
    verify_bundle_attestation,
)

PROJECT_ID = "plexiform-notch-505916-n0"
ZONE = "us-central1-a"
INSTANCE_NAME = "vps-offshoredl"
INSTANCE_ID = "7443716177155138345"
ISSUER = "https://accounts.google.com"
KID = "fixture-pinned-kid"
FETCH_EPOCH = 1_700_000_100
FETCH_UTC = datetime.fromtimestamp(FETCH_EPOCH, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _b64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _unsigned(value: int) -> bytes:
    return value.to_bytes((value.bit_length() + 7) // 8, "big")


def _jwk(public_key: rsa.RSAPublicKey, *, kid: str = KID) -> dict[str, object]:
    numbers = public_key.public_numbers()
    return {
        "alg": "RS256",
        "e": _b64url(_unsigned(numbers.e)),
        "kid": kid,
        "kty": "RSA",
        "n": _b64url(_unsigned(numbers.n)),
        "use": "sig",
    }


def _jwt(
    private_key: rsa.RSAPrivateKey,
    claims: dict[str, object],
    *,
    header: dict[str, object] | None = None,
) -> str:
    protected = header or {"alg": "RS256", "kid": KID, "typ": "JWT"}
    signing_input = b".".join(
        (_b64url(_canonical_bytes(protected)).encode(), _b64url(_canonical_bytes(claims)).encode())
    )
    signature = private_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    return signing_input.decode("ascii") + "." + _b64url(signature)


def _hs256_jwt(claims: dict[str, object], modulus: str) -> str:
    header = {"alg": "HS256", "kid": KID, "typ": "JWT"}
    signing_input = b".".join(
        (_b64url(_canonical_bytes(header)).encode(), _b64url(_canonical_bytes(claims)).encode())
    )
    key = base64.urlsafe_b64decode(modulus + "=" * (-len(modulus) % 4))
    signature = hmac.new(key, signing_input, hashlib.sha256).digest()
    return signing_input.decode("ascii") + "." + _b64url(signature)


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical_bytes(value) + b"\n")


def _read_attestation(bundle: Path) -> dict[str, Any]:
    return json.loads(
        (bundle / "receipts" / "attestation.json").read_text(encoding="utf-8")
    )


def _write_attestation(bundle: Path, value: dict[str, Any]) -> None:
    _write_json(bundle / "receipts" / "attestation.json", value)


def _resign_attestation(
    bundle: Path,
    signing_key: rsa.RSAPrivateKey,
    claims: dict[str, object],
) -> None:
    attestation = _read_attestation(bundle)
    attestation["raw_token"] = _jwt(signing_key, claims)
    _write_attestation(bundle, attestation)


def _anchor_payload(keys: list[dict[str, object]]) -> dict[str, object]:
    return {
        "schema": "offshore_dl.google_oidc_pinned_jwks",
        "schema_version": 1,
        "provenance": {
            "issuer": ISSUER,
            "jwks_uri": "https://www.googleapis.com/oauth2/v3/certs",
            "fetch_utc": "2026-08-22T15:08:58Z",
            "http_response": {
                "status": 200,
                "final_url": "https://www.googleapis.com/oauth2/v3/certs",
                "date": "Sat, 22 Aug 2026 15:08:13 GMT",
                "cache_control": "public, max-age=23982, must-revalidate, no-transform",
                "age": "46",
                "expires": "Sat, 22 Aug 2026 21:47:55 GMT",
                "etag": None,
                "content_type": "application/json; charset=UTF-8",
            },
            "retrieval": {
                "parallel_web_skill_loaded": True,
                "parallel_cli_version": "0.9.2",
                "parallel_cli_status": "not_authenticated",
                "fallback": "single_direct_official_https_request",
            },
            "replay_disclosure": "Pinned public fixture; offline verification only.",
        },
        "keys": keys,
    }


def _claims(audience: str) -> dict[str, object]:
    return {
        "aud": audience,
        "iss": ISSUER,
        "iat": FETCH_EPOCH - 100,
        "exp": FETCH_EPOCH + 100,
        "google": {
            "compute_engine": {
                "project_id": PROJECT_ID,
                "zone": ZONE,
                "instance_id": INSTANCE_ID,
                "instance_name": INSTANCE_NAME,
            }
        },
    }


def _build_bundle(
    tmp_path: Path,
    private_key: rsa.RSAPrivateKey,
    *,
    anchor_key: rsa.RSAPrivateKey | None = None,
    bundled_key: dict[str, object] | None = None,
) -> tuple[Path, Path]:
    bundle = tmp_path / "bundle"
    anchor_path = tmp_path / "anchor.json"
    pinned_key = _jwk((anchor_key or private_key).public_key())
    _write_json(anchor_path, _anchor_payload([pinned_key]))
    _write_json(bundle / "core-hash-manifest.json", {"fixture": "core"})
    _write_json(
        bundle / "receipts" / "execution.json",
        {"attempt_id": "attempt-1", "manifest_hash": f"sha256:{'a' * 64}"},
    )
    _write_json(bundle / "receipts" / "validator.json", {"verdict": "complete"})
    _write_json(
        bundle / "receipts" / "smoke-validator-detail.json",
        {"verdict": "complete", "detail": "bound"},
    )
    execution = json.loads(
        (bundle / "receipts" / "execution.json").read_text(encoding="utf-8")
    )
    audience_payload = {
        "campaign_id": "rrv1-smoke_cdf-20260822T120000Z",
        "attempt_id": execution["attempt_id"],
        "manifest_sha256": execution["manifest_hash"],
        "core_hash_manifest_sha256": _sha256(bundle / "core-hash-manifest.json"),
        "execution_receipt_sha256": _sha256(bundle / "receipts" / "execution.json"),
        "validator_receipt_sha256": _sha256(bundle / "receipts" / "validator.json"),
        "smoke_validator_detail_sha256": _sha256(
            bundle / "receipts" / "smoke-validator-detail.json"
        ),
    }
    audience = "urn:offshore-dl:rrv1:" + hashlib.sha256(
        _canonical_bytes(audience_payload)
    ).hexdigest()
    _write_json(
        bundle / "receipts" / "attestation.json",
        {
            "schema": "offshore_dl.bundle_attestation",
            "schema_version": 1,
            "audience_payload": audience_payload,
            "audience": audience,
            "raw_token": _jwt(private_key, _claims(audience)),
            "fetch_utc": FETCH_UTC,
            "bundled_jwks": {"keys": [bundled_key or pinned_key]},
            "replay_disclosure": (
                "Token verification is replayed at retained fetch_utc against the pinned "
                "anchor; no current-time or network trust is introduced."
            ),
        },
    )
    return bundle, anchor_path


@pytest.fixture
def signing_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def test_happy_offline_uses_no_fetcher(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)

    def forbidden_fetcher(*args: object, **kwargs: object) -> None:
        raise AssertionError("offline verification must not call fetcher")

    assert verify_bundle_attestation(bundle, anchor_path, forbidden_fetcher) is None


def test_smoke_validator_detail_one_byte_mutation_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    detail_path = bundle / "receipts" / "smoke-validator-detail.json"
    detail_path.write_bytes(detail_path.read_bytes() + b" ")

    with pytest.raises(BundleAttestationError, match="audience payload"):
        verify_bundle_attestation(bundle, anchor_path)


def test_forged_digest_and_audience_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    attestation = _read_attestation(bundle)
    payload = attestation["audience_payload"]
    assert isinstance(payload, dict)
    payload["core_hash_manifest_sha256"] = f"sha256:{'0' * 64}"
    attestation["audience"] = "urn:offshore-dl:rrv1:" + hashlib.sha256(
        _canonical_bytes(payload)
    ).hexdigest()
    _write_attestation(bundle, attestation)

    with pytest.raises(BundleAttestationError, match="audience payload"):
        verify_bundle_attestation(bundle, anchor_path)


def test_tampered_token_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    attestation = _read_attestation(bundle)
    token = attestation["raw_token"]
    assert isinstance(token, str)
    replacement = "A" if token[-1] != "A" else "B"
    attestation["raw_token"] = token[:-1] + replacement
    _write_attestation(bundle, attestation)

    with pytest.raises(BundleAttestationError, match="signature"):
        verify_bundle_attestation(bundle, anchor_path)


@pytest.mark.parametrize("_same_kid_selector", [None], ids=["same_kid"])
def test_attacker_token_same_pinned_kid_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
    _same_kid_selector: None,
) -> None:
    assert _same_kid_selector is None
    attacker_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    bundle, anchor_path = _build_bundle(
        tmp_path,
        attacker_key,
        anchor_key=signing_key,
        bundled_key=_jwk(attacker_key.public_key()),
    )

    with pytest.raises(BundleAttestationError):
        verify_bundle_attestation(bundle, anchor_path)


def test_bundled_jwks_byte_mismatch_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    attacker_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    bundle, anchor_path = _build_bundle(
        tmp_path,
        signing_key,
        bundled_key=_jwk(attacker_key.public_key()),
    )

    with pytest.raises(BundleAttestationError, match="does not match pinned"):
        verify_bundle_attestation(bundle, anchor_path)


def test_duplicate_kid_in_anchor_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
    anchor["keys"].append(dict(anchor["keys"][0]))
    _write_json(anchor_path, anchor)

    with pytest.raises(BundleAttestationError, match="duplicate kid"):
        verify_bundle_attestation(bundle, anchor_path)


def test_duplicate_kid_in_bundled_snapshot_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    attestation = _read_attestation(bundle)
    keys = attestation["bundled_jwks"]["keys"]
    keys.append(dict(keys[0]))
    _write_attestation(bundle, attestation)

    with pytest.raises(BundleAttestationError, match="duplicate kid"):
        verify_bundle_attestation(bundle, anchor_path)


def test_ec_pinned_key_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
    anchor["keys"][0]["kty"] = "EC"
    _write_json(anchor_path, anchor)

    with pytest.raises(BundleAttestationError, match="kty must be RSA"):
        verify_bundle_attestation(bundle, anchor_path)


def test_malformed_base64url_modulus_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
    anchor["keys"][0]["n"] = "not+base64url="
    _write_json(anchor_path, anchor)

    with pytest.raises(BundleAttestationError, match="strict base64url"):
        verify_bundle_attestation(bundle, anchor_path)


def test_missing_anchor_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    anchor_path.unlink()

    with pytest.raises(BundleAttestationError, match="pinned anchor is missing"):
        verify_bundle_attestation(bundle, anchor_path)


@pytest.mark.parametrize("mutation", ["schema", "provenance"])
def test_malformed_anchor_schema_or_provenance_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
    mutation: str,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
    if mutation == "schema":
        anchor["schema_version"] = 2
    else:
        del anchor["provenance"]["http_response"]
    _write_json(anchor_path, anchor)

    with pytest.raises(BundleAttestationError, match="schema|provenance"):
        verify_bundle_attestation(bundle, anchor_path)


def test_alg_none_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    attestation = _read_attestation(bundle)
    audience = attestation["audience"]
    assert isinstance(audience, str)
    attestation["raw_token"] = _jwt(
        signing_key,
        _claims(audience),
        header={"alg": "none", "kid": KID, "typ": "JWT"},
    )
    _write_attestation(bundle, attestation)

    with pytest.raises(BundleAttestationError, match="alg must be exactly RS256"):
        verify_bundle_attestation(bundle, anchor_path)


def test_hs256_over_pinned_modulus_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    attestation = _read_attestation(bundle)
    anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
    audience = attestation["audience"]
    modulus = anchor["keys"][0]["n"]
    assert isinstance(audience, str)
    assert isinstance(modulus, str)
    attestation["raw_token"] = _hs256_jwt(_claims(audience), modulus)
    _write_attestation(bundle, attestation)

    with pytest.raises(BundleAttestationError, match="alg must be exactly RS256"):
        verify_bundle_attestation(bundle, anchor_path)


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ({"kid": KID, "typ": "JWT"}, "alg"),
        ({"alg": "RS256", "typ": "JWT"}, "kid"),
        ({"alg": "RS256", "kid": "not-pinned", "typ": "JWT"}, "not pinned"),
    ],
)
def test_missing_alg_kid_or_unpinned_kid_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
    header: dict[str, object],
    message: str,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    attestation = _read_attestation(bundle)
    audience = attestation["audience"]
    assert isinstance(audience, str)
    attestation["raw_token"] = _jwt(signing_key, _claims(audience), header=header)
    _write_attestation(bundle, attestation)

    with pytest.raises(BundleAttestationError, match=message):
        verify_bundle_attestation(bundle, anchor_path)


def test_expired_relative_to_now_but_valid_at_fetch_utc_accepted(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)

    assert datetime.now(tz=UTC).timestamp() > FETCH_EPOCH + 100
    assert verify_bundle_attestation(bundle, anchor_path) is None


@pytest.mark.parametrize("case", ["future_iat", "missing_exp", "bool_iat", "bool_exp"])
def test_invalid_iat_or_exp_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
    case: str,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    attestation = _read_attestation(bundle)
    audience = attestation["audience"]
    assert isinstance(audience, str)
    claims = _claims(audience)
    if case == "future_iat":
        claims["iat"] = FETCH_EPOCH + 1
    elif case == "missing_exp":
        del claims["exp"]
    elif case == "bool_iat":
        claims["iat"] = True
    else:
        claims["exp"] = False
    _resign_attestation(bundle, signing_key, claims)

    with pytest.raises(BundleAttestationError, match="iat and exp|fetch_utc"):
        verify_bundle_attestation(bundle, anchor_path)


def test_malformed_fetch_timestamp_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    attestation = _read_attestation(bundle)
    attestation["fetch_utc"] = "2023-11-14 22:15:00"
    _write_attestation(bundle, attestation)

    with pytest.raises(BundleAttestationError, match="UTC timestamp"):
        verify_bundle_attestation(bundle, anchor_path)


@pytest.mark.parametrize(
    "field",
    ["project_id", "zone", "instance_id", "instance_name"],
)
def test_each_contract_identity_field_mutation_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
    field: str,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    attestation = _read_attestation(bundle)
    audience = attestation["audience"]
    assert isinstance(audience, str)
    claims = _claims(audience)
    google = claims["google"]
    assert isinstance(google, dict)
    engine = google["compute_engine"]
    assert isinstance(engine, dict)
    engine[field] = "attacker-value"
    _resign_attestation(bundle, signing_key, claims)

    with pytest.raises(BundleAttestationError, match=field):
        verify_bundle_attestation(bundle, anchor_path)


def test_noncanonical_issuer_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    attestation = _read_attestation(bundle)
    audience = attestation["audience"]
    assert isinstance(audience, str)
    claims = _claims(audience)
    claims["iss"] = "accounts.google.com"
    _resign_attestation(bundle, signing_key, claims)

    with pytest.raises(BundleAttestationError, match="issuer"):
        verify_bundle_attestation(bundle, anchor_path)


def test_signed_wrong_audience_rejected(
    tmp_path: Path,
    signing_key: rsa.RSAPrivateKey,
) -> None:
    bundle, anchor_path = _build_bundle(tmp_path, signing_key)
    claims = _claims("urn:offshore-dl:rrv1:" + "0" * 64)
    _resign_attestation(bundle, signing_key, claims)

    with pytest.raises(BundleAttestationError, match="JWT audience"):
        verify_bundle_attestation(bundle, anchor_path)

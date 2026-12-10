"""Exercise the migrated schema through a real, disposable PostgREST API."""
import base64
import concurrent.futures
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.request

A = "aaaaaaaa-1111-4111-8111-111111111111"
B = "bbbbbbbb-2222-4222-8222-222222222222"
ENDPOINT = os.environ["KOSTMATE_TEST_API"]
SECRET = os.environ["KOSTMATE_TEST_JWT_SECRET"].encode()


def b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=")


def token(user):
    claims = {"sub": user, "role": "authenticated", "exp": int(time.time()) + 180,
              "user_metadata": {"display_name": "Fixture owner"}}
    body = b64(b'{"alg":"HS256","typ":"JWT"}') + b"." + b64(json.dumps(claims).encode())
    return (body + b"." + b64(hmac.new(SECRET, body, hashlib.sha256).digest())).decode()


def request(path, user=None, method="GET", body=None, accept=200):
    headers = {"Content-Type": "application/json", "Prefer": "return=representation"}
    if user:
        headers["Authorization"] = "Bearer " + token(user)
    call = urllib.request.Request(ENDPOINT + path, headers=headers, method=method,
                                  data=json.dumps(body).encode() if body is not None else None)
    try:
        response = urllib.request.urlopen(call, timeout=5)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        payload = response.read()
        status = response.status
    expected = (accept,) if isinstance(accept, int) else accept
    assert status in expected, (method, path, status, payload)
    result = json.loads(payload) if payload else None
    return (status, result) if len(expected) > 1 else result


def apply(user, revision, changes, owner=None, accept=200):
    return request("/rpc/kostmate_apply", user, "POST",
                   {"p_owner": owner or user, "p_expected_revision": revision, "p_changes": changes}, accept)


def snapshot(user, owner=None, accept=200):
    return request("/rpc/kostmate_workspace", user, "POST", {"p_owner": owner or user}, accept)


APPLE = {"id": "fixture-apple", "name": "Apple", "category": "pantry", "quantity": 2, "unit": "pcs",
         "purchased_on": "2026-12-10", "expiry_kind": "unknown", "notes": "", "detected_class": "apple",
         "original_detected_class": "banana", "detection_origin": "onnx_corrected", "model_confidence": .78,
         "created_at": "2026-12-10T04:00:00Z", "updated_at": "2026-12-10T04:00:00Z", "demo": False}


def verify():
    assert snapshot(A)["inventory"] == []
    request("/inventory_items", accept=(401, 403))
    request("/inventory_items", method="POST", body={**APPLE, "user_id": A}, accept=(401, 403))
    request("/rpc/kostmate_workspace", method="POST", body={"p_owner": A}, accept=(401, 403, 404))
    assert snapshot(B, A, 403)["code"] == "42501"
    assert apply(B, 0, {"inventory_upsert": [APPLE]}, A, 403)["code"] == "42501"

    purchase = {"id": "fixture-shopping", "name": "Buy rice", "category": "pantry", "quantity": 1,
                "checked": False, "purchased": False, "demo": False}
    entry = {"id": "fixture-activity", "message": "Added Apple", "at": "2026-12-10T04:00:00Z", "demo": False}
    settings = {"display_name": "Account A", "warning_days": 10, "inventory_view": "list"}
    assert apply(A, 0, {"inventory_upsert": [{**APPLE, "user_id": B, "image_ref": "ignored"}],
                         "settings": settings, "shopping_upsert": [purchase], "activity_upsert": [entry]})["revision"] == 1
    a = snapshot(A)
    assert a["profile"] == {**settings, "revision": 1}
    assert a["inventory"][0]["expires_on"] is None
    assert a["inventory"][0]["purchased_on"] == APPLE["purchased_on"]
    assert a["inventory"][0]["detection_origin"] == "onnx_corrected"
    assert a["inventory"][0]["original_detected_class"] == "banana"
    assert a["shopping"][0]["name"] == purchase["name"] and a["activity"][0]["message"] == entry["message"]

    assert apply(B, 0, {"inventory_upsert": [{**APPLE, "name": "Account B apple"}]})["revision"] == 1
    assert request("/inventory_items", B)[0]["name"] == "Account B apple"
    assert request(f"/inventory_items?user_id=eq.{A}", B) == []
    for table in ("profiles", "shopping_items", "inventory_activity", "guest_inventory_imports"):
        assert request(f"/{table}?user_id=eq.{A}", B) == []
    row = request("/inventory_items", A)[0]
    assert row["user_id"] == A and row["image_ref"] is None
    request("/inventory_items", A, "POST", {**APPLE, "user_id": A}, 403)
    request("/inventory_items?id=eq.fixture-apple", B, "PATCH", {"user_id": A}, 403)
    request("/inventory_items?id=eq.fixture-apple", A, "DELETE", accept=403)

    guest = {**APPLE, "id": "guest-1", "name": "Guest apple"}
    sample = {**APPLE, "id": "sample-1", "demo": True}
    invalid = {**guest, "id": "bad-number", "quantity": -1}
    assert apply(A, 1, {"settings": {**settings, "warning_days": 12},
                         "import_inventory": [guest, invalid]}, accept=400)["code"] == "23514"
    assert snapshot(A) == a  # The profile, valid candidate, and import receipts rolled back together.
    assert apply(A, 1, {"inventory_upsert": [{**APPLE, "expiry_kind": "known"}]}, accept=400)["code"] == "23514"
    assert apply(A, 1, {"inventory_upsert": [{**APPLE, "model_confidence": 1.1}]}, accept=400)["code"] == "23514"
    assert apply(A, 1, {"import_inventory": [guest, sample, {**APPLE, "name": "Do not overwrite"}]})["imported"] == 1
    assert apply(A, 2, {"import_inventory": [guest]})["imported"] == 0
    assert next(row for row in snapshot(A)["inventory"] if row["id"] == APPLE["id"])["name"] == APPLE["name"]
    assert apply(A, 3, {"inventory_delete": ["guest-1"], "shopping_upsert": [{**purchase, "checked": True, "purchased": True}]})["revision"] == 4
    assert apply(A, 4, {"import_inventory": [guest]})["imported"] == 0
    assert snapshot(A)["shopping"][0]["purchased"]

    def write(quantity):
        return apply(A, 5, {"inventory_upsert": [{**APPLE, "quantity": quantity}]}, accept=(200, 409))

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        assert sorted(status for status, _ in pool.map(write, [3, 4])) == [200, 409]
    assert snapshot(A)["profile"]["revision"] == 6
    assert snapshot(A)["inventory"][0]["quantity"] in (3, 4)
    assert apply(A, 6, {"inventory_delete": [APPLE["id"]], "shopping_delete": [purchase["id"]],
                         "activity_delete": [entry["id"]]})["revision"] == 7
    end = snapshot(A)
    assert not any(end[key] for key in ("inventory", "shopping", "activity"))
    assert snapshot(B)["inventory"][0]["name"] == "Account B apple"
    print("PostgREST isolation, constraints, CRUD, import rollback and idempotence, concurrent writes passed.")


def verify_mutation_policies():
    path = "/inventory_items"
    owned = {**APPLE, "id": "policy-check", "user_id": A}
    assert request(path, A, "POST", owned, 201)[0]["user_id"] == A
    assert request(path, B, "POST", owned, 403)["code"] == "42501"
    target = path + "?id=eq.policy-check"
    assert request(target, B, "PATCH", {"quantity": 4}) == []
    assert request(target, B, "DELETE") == []
    assert request(target, A, "PATCH", {"user_id": B}, 403)["code"] == "42501"
    assert request(target, A, "PATCH", {"quantity": 4})[0]["quantity"] == 4
    assert request(target, A, "DELETE")[0]["user_id"] == A
    print("PostgREST INSERT, UPDATE and DELETE policies passed with fixture-only mutation grants.")


if __name__ == "__main__":
    for _ in range(50):
        try:
            snapshot(A)
        except (OSError, AssertionError):
            time.sleep(.2)
        else:
            break
    (verify_mutation_policies if "--mutation-policies" in sys.argv else verify)()

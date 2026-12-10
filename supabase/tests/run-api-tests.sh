#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

fixture="kostmate-phase7-${BASHPID}"
secret=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
cleanup() {
  docker rm -f "$fixture-api" "$fixture-db" >/dev/null 2>&1 || true
  docker network rm "$fixture" >/dev/null 2>&1 || true
}
trap cleanup EXIT
docker network create "$fixture" >/dev/null
docker run -d --network "$fixture" --name "$fixture-db" -e POSTGRES_PASSWORD="$secret" postgres:17-alpine >/dev/null

for _ in {1..30}; do
  if docker exec "$fixture-db" pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; then break; fi
  sleep 1
done

psql() {
  docker exec -i "$fixture-db" psql -X -U postgres -v ON_ERROR_STOP=1 -q
}
psql < bootstrap.sql
psql < ../migrations/20261210000000_phase7_workspace.sql
docker run -d --network "$fixture" --name "$fixture-api" -p 127.0.0.1::3000 \
  -e PGRST_DB_URI="postgres://postgres:$secret@$fixture-db:5432/postgres" \
  -e PGRST_DB_ANON_ROLE=anon -e PGRST_JWT_SECRET="$secret" postgrest/postgrest:v13.0.7 >/dev/null
endpoint="http://$(docker port "$fixture-api" 3000/tcp)"
KOSTMATE_TEST_API="$endpoint" KOSTMATE_TEST_JWT_SECRET="$secret" python3 verify_api.py

# In production clients have SELECT and RPC privileges. Exercise the mutation
# RLS policies directly by granting table writes only in this disposable database.
psql <<'SQL'
grant insert, update, delete on public.inventory_items to authenticated;
SQL
KOSTMATE_TEST_API="$endpoint" KOSTMATE_TEST_JWT_SECRET="$secret" python3 verify_api.py --mutation-policies

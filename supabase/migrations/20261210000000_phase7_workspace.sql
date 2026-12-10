begin;

create table public.profiles (
  user_id uuid not null references auth.users(id) on delete cascade primary key,
  display_name text not null default '' check (length(display_name) <= 60),
  warning_days integer not null default 7 check (warning_days between 0 and 365),
  inventory_view text not null default 'grid' check (inventory_view in ('grid', 'list')),
  revision bigint not null default 0 check (revision >= 0)
);

create table public.inventory_items (
  user_id uuid not null references auth.users(id) on delete cascade,
  id text not null check (length(id) between 1 and 128),
  name text not null check (length(btrim(name)) > 0),
  category text not null check (category in ('pantry', 'beauty', 'essentials', 'other')),
  detected_class text,
  detection_origin text check (detection_origin in ('simulated', 'onnx', 'onnx_corrected', 'manual')),
  original_detected_class text,
  model_confidence double precision check (model_confidence between 0 and 1),
  quantity double precision not null check (quantity >= 0 and quantity < 'Infinity'),
  unit text not null check (length(btrim(unit)) > 0),
  brand text,
  purchased_on date not null check (isfinite(purchased_on)),
  expiry_kind text not null check (expiry_kind in ('known', 'unknown', 'not_applicable')),
  expires_on date check (isfinite(expires_on)),
  opened_on date check (isfinite(opened_on)),
  pao_months integer check (pao_months between 1 and 120),
  low_stock_at double precision check (low_stock_at >= 0 and low_stock_at < 'Infinity'),
  notes text not null,
  created_at timestamptz not null check (isfinite(created_at)),
  updated_at timestamptz not null check (isfinite(updated_at)),
  demo boolean not null,
  image_ref text,
  check ((expiry_kind = 'known') = (expires_on is not null)),
  check (detected_class in ('apple', 'banana', 'egg', 'milk', 'rice', 'bread', 'sunscreen', 'moisturizer', 'serum', 'lipstick', 'shampoo', 'toothbrush')),
  check (original_detected_class in ('apple', 'banana', 'egg', 'milk', 'rice', 'bread', 'sunscreen', 'moisturizer', 'serum', 'lipstick', 'shampoo', 'toothbrush')),
  primary key (user_id, id)
);

create table public.shopping_items (
  user_id uuid not null references auth.users(id) on delete cascade,
  id text not null check (length(id) between 1 and 128),
  name text not null check (length(btrim(name)) > 0),
  category text not null check (category in ('pantry', 'beauty', 'essentials', 'other')),
  quantity double precision not null check (quantity > 0 and quantity < 'Infinity'),
  checked boolean not null,
  purchased boolean not null check (not purchased or checked),
  source_item_id text,
  demo boolean not null,
  created_at timestamptz not null default clock_timestamp(),
  primary key (user_id, id)
);

create table public.inventory_activity (
  user_id uuid not null references auth.users(id) on delete cascade,
  id text not null check (length(id) between 1 and 128),
  message text not null,
  at timestamptz not null check (isfinite(at)),
  demo boolean not null,
  primary key (user_id, id)
);

create table public.guest_inventory_imports (
  user_id uuid not null references auth.users(id) on delete cascade,
  id text not null check (length(id) between 1 and 128),
  imported_at timestamptz not null default now(),
  primary key (user_id, id)
);

create index inventory_owner_expiry on public.inventory_items (user_id, expires_on);
create index shopping_owner_created on public.shopping_items (user_id, created_at desc);
create index activity_owner_at on public.inventory_activity (user_id, at desc);

do $policies$
declare
  relation text;
begin
  foreach relation in array array['profiles', 'inventory_items', 'shopping_items', 'inventory_activity', 'guest_inventory_imports']
  loop
    execute format('alter table public.%I enable row level security', relation);
    execute format('create policy read_own on public.%I for select to authenticated using ((select auth.uid()) = user_id)', relation);
    execute format('create policy insert_own on public.%I for insert to authenticated with check ((select auth.uid()) = user_id)', relation);
    execute format('create policy update_own on public.%I for update to authenticated using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id)', relation);
    execute format('create policy delete_own on public.%I for delete to authenticated using ((select auth.uid()) = user_id)', relation);
    -- All client writes must participate in the workspace revision lock.
    execute format('revoke all on public.%I from public, anon, authenticated', relation);
    execute format('grant select on public.%I to authenticated', relation);
  end loop;
end
$policies$;

create function public.kostmate_workspace(p_owner uuid)
returns jsonb
language plpgsql stable security invoker set search_path = ''
as $$
begin
  if auth.uid() is null or auth.uid() is distinct from p_owner then
    raise exception 'Workspace owner does not match the current session' using errcode = '42501';
  end if;

  return (select jsonb_build_object(
    'profile', (select to_jsonb(p) - 'user_id' from public.profiles p where p.user_id = p_owner),
    'inventory', coalesce((select jsonb_agg(to_jsonb(i) - 'user_id' - 'image_ref' order by i.created_at desc, i.id)
      from public.inventory_items i where i.user_id = p_owner), '[]'::jsonb),
    'shopping', coalesce((select jsonb_agg(to_jsonb(s) - 'user_id' - 'created_at' order by s.created_at desc, s.id)
      from public.shopping_items s where s.user_id = p_owner), '[]'::jsonb),
    'activity', coalesce((select jsonb_agg(to_jsonb(a) - 'user_id' order by a.at desc, a.id)
      from public.inventory_activity a where a.user_id = p_owner), '[]'::jsonb),
    'guest_import_ids', coalesce((select jsonb_agg(r.id)
      from public.guest_inventory_imports r where r.user_id = p_owner), '[]'::jsonb)
  ));
end;
$$;

create function public.kostmate_apply(p_owner uuid, p_expected_revision bigint, p_changes jsonb)
returns jsonb
language plpgsql security definer set search_path = ''
as $$
declare
  current_revision bigint;
  imported_count integer;
begin
  if auth.uid() is null or auth.uid() is distinct from p_owner then
    raise exception 'Workspace owner does not match the current session' using errcode = '42501';
  end if;

  insert into public.profiles (user_id, display_name)
  values (p_owner, left(coalesce(auth.jwt() -> 'user_metadata' ->> 'display_name', ''), 60))
  on conflict (user_id) do nothing;
  select revision into current_revision from public.profiles where user_id = p_owner for update;

  if current_revision is distinct from p_expected_revision then
    raise exception 'Workspace changed on another device' using errcode = 'PT409';
  end if;

  if p_changes ? 'settings' then
    update public.profiles
    set display_name = p_changes -> 'settings' ->> 'display_name',
        warning_days = (p_changes -> 'settings' ->> 'warning_days')::integer,
        inventory_view = p_changes -> 'settings' ->> 'inventory_view'
    where user_id = p_owner;
  end if;

  delete from public.inventory_items
  where user_id = p_owner and id in (
    select jsonb_array_elements_text(p_changes -> 'inventory_delete')
  );

  insert into public.inventory_items (
    user_id, id, name, category, detected_class, detection_origin, original_detected_class,
    model_confidence, quantity, unit, brand, purchased_on, expiry_kind, expires_on, opened_on,
    pao_months, low_stock_at, notes, created_at, updated_at, demo
  )
  select
    p_owner, r.id, r.name, r.category, r.detected_class, r.detection_origin,
    r.original_detected_class, r.model_confidence, r.quantity, r.unit, r.brand, r.purchased_on,
    r.expiry_kind, r.expires_on, r.opened_on, r.pao_months, r.low_stock_at, r.notes, r.created_at,
    r.updated_at, r.demo
  from jsonb_populate_recordset(null::public.inventory_items, p_changes -> 'inventory_upsert') r
  on conflict (user_id, id) do update set
    name = excluded.name, category = excluded.category, detected_class = excluded.detected_class,
    detection_origin = excluded.detection_origin,
    original_detected_class = excluded.original_detected_class,
    model_confidence = excluded.model_confidence, quantity = excluded.quantity, unit = excluded.unit,
    brand = excluded.brand, purchased_on = excluded.purchased_on, expiry_kind = excluded.expiry_kind,
    expires_on = excluded.expires_on, opened_on = excluded.opened_on,
    pao_months = excluded.pao_months, low_stock_at = excluded.low_stock_at, notes = excluded.notes,
    updated_at = excluded.updated_at, demo = excluded.demo;

  delete from public.shopping_items
  where user_id = p_owner and id in (
    select jsonb_array_elements_text(p_changes -> 'shopping_delete')
  );

  insert into public.shopping_items (
    user_id, id, name, category, quantity, checked, purchased, source_item_id, demo
  )
  select
    p_owner, r.id, r.name, r.category, r.quantity, r.checked, r.purchased, r.source_item_id, r.demo
  from jsonb_populate_recordset(null::public.shopping_items, p_changes -> 'shopping_upsert') r
  on conflict (user_id, id) do update set
    name = excluded.name, category = excluded.category, quantity = excluded.quantity,
    checked = excluded.checked, purchased = excluded.purchased,
    source_item_id = excluded.source_item_id, demo = excluded.demo;

  delete from public.inventory_activity
  where user_id = p_owner and id in (
    select jsonb_array_elements_text(p_changes -> 'activity_delete')
  );

  insert into public.inventory_activity (
    user_id, id, message, at, demo
  )
  select
    p_owner, r.id, r.message, r.at, r.demo
  from jsonb_populate_recordset(null::public.inventory_activity, p_changes -> 'activity_upsert') r
  on conflict (user_id, id) do update set
    message = excluded.message, at = excluded.at, demo = excluded.demo;

  -- Claim each guest ID once per account, including IDs already present in cloud inventory.
  with candidates as (
    select * from jsonb_populate_recordset(null::public.inventory_items, p_changes -> 'import_inventory')
    where demo is false and id not like 'sample-%'
  ), claimed as (
    insert into public.guest_inventory_imports (user_id, id)
    select p_owner, id from candidates
    on conflict (user_id, id) do nothing
    returning id
  )
  insert into public.inventory_items (
    user_id, id, name, category, detected_class, detection_origin, original_detected_class,
    model_confidence, quantity, unit, brand, purchased_on, expiry_kind, expires_on, opened_on,
    pao_months, low_stock_at, notes, created_at, updated_at, demo
  )
  select
    p_owner, r.id, r.name, r.category, r.detected_class, r.detection_origin,
    r.original_detected_class, r.model_confidence, r.quantity, r.unit, r.brand, r.purchased_on,
    r.expiry_kind, r.expires_on, r.opened_on, r.pao_months, r.low_stock_at, r.notes, r.created_at,
    r.updated_at, r.demo
  from candidates r join claimed using (id)
  on conflict (user_id, id) do nothing;
  get diagnostics imported_count = row_count;

  update public.profiles set revision = revision + 1 where user_id = p_owner returning revision into current_revision;
  return jsonb_build_object('revision', current_revision, 'imported', imported_count);
end;
$$;

revoke all on function public.kostmate_workspace(uuid) from public, anon, authenticated;
revoke all on function public.kostmate_apply(uuid, bigint, jsonb) from public, anon, authenticated;
grant execute on function public.kostmate_workspace(uuid) to authenticated;
grant execute on function public.kostmate_apply(uuid, bigint, jsonb) to authenticated;

commit;

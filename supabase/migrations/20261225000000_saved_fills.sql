-- Filled forms that a signed-in user saved. Source files are not stored.
create table if not exists heywrite.saved_fills (
  tenant_id uuid not null default nullif(current_setting('app.tenant_id', true), '')::uuid,
  id uuid not null default gen_random_uuid(),
  primary key (tenant_id, id),
  name text not null check (char_length(name) <= 200),
  template bytea not null check (octet_length(template) <= 10485760),
  result jsonb not null check (jsonb_typeof(result) = 'object'),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

do $$
declare
  predicate constant text := $p$tenant_id = nullif(current_setting('app.tenant_id', true), '')::uuid$p$;
begin
  alter table heywrite.saved_fills enable row level security;
  alter table heywrite.saved_fills force row level security;
  drop policy if exists tenant_access on heywrite.saved_fills;
  drop policy if exists tenant_guard on heywrite.saved_fills;
  execute format('create policy tenant_access on heywrite.saved_fills as permissive for all to public using (%s) with check (%s)', predicate, predicate);
  execute format('create policy tenant_guard on heywrite.saved_fills as restrictive for all to public using (%s) with check (%s)', predicate, predicate);
end
$$;

revoke all on heywrite.saved_fills from public, heywrite_app;
grant select, insert, update, delete on heywrite.saved_fills to heywrite_app;

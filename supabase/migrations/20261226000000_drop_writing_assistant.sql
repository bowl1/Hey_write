-- Remove everything the old writing assistant stored. Only saved_fills is still used.
drop table if exists
  heywrite.session_summaries,
  heywrite.messages,
  heywrite.agent_runs,
  heywrite.agent_sessions,
  heywrite.memory_profiles,
  heywrite.templates,
  heywrite.default_template_vectors,
  heywrite.schema_imports;

-- Copies from before the shared schema.
drop table if exists
  public.messages,
  public.agent_runs,
  public.agent_sessions,
  public.templates,
  public.heywrite_default_template_vectors;

drop table if exists
  tenant_8d31fa93a39a4aa0a99b947d5497a856.messages,
  tenant_8d31fa93a39a4aa0a99b947d5497a856.agent_runs,
  tenant_8d31fa93a39a4aa0a99b947d5497a856.agent_sessions,
  tenant_8d31fa93a39a4aa0a99b947d5497a856.templates;
drop schema if exists tenant_8d31fa93a39a4aa0a99b947d5497a856;

-- Ultimecia: other Forwards enter dull; Time Compression (Special:
-- 《S》《水》《水》《水》, no dull icon) freezes them.
return {
    enters_undulled = true,
    entry_dulls_other_forwards = true,
    activated = { cp_cost = { "Water", "Water", "Water" }, special_discard = true,
        on_resolve = function(ctx) ctx:freeze_other_forwards() end }
}

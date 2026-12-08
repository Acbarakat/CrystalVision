-- Ultimecia: other Forwards enter dull; Time Compression freezes them.
return {
    enters_undulled = true,
    entry_dulls_other_forwards = true,
    activated = { cp_cost = { "Water", "Water", "Water" }, dull_source = true,
        on_resolve = function(ctx) ctx:freeze_other_forwards() end }
}

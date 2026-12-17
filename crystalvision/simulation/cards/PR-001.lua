-- PR-001 Sephiroth: Hell's Gate 《S》《2》《Dull》: Choose 1 Backup. Break it.
-- "Choose 1 Backup" is unqualified, so either player's Backup is legal; the
-- ability needs a legal (not "cannot be chosen") Backup to be activated.
return { activated = { cp_cost = { "any", "any" }, dull_source = true, special_discard = true,
    condition = function(ctx) return ctx:has_target({ kind = "backup" }) end,
    on_resolve = function(ctx) local t = ctx:choose_backup(); if t then t:destroy() end end } }

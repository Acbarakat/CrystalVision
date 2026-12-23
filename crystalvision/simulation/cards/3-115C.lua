-- Cannoneer (3-115C): 《雷》《1》《ダル》, put Cannoneer and 1 Backup other than
-- Cannoneer into the Break Zone: Choose 1 Forward. Deal it 7000 damage.
return {
    activated = {
        cp_cost = { "Lightning", "any" },
        dull_source = true,
        discard_source = true,
        sacrifice_backup = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(7000) end
        end,
    },
}

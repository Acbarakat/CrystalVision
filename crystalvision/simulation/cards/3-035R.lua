-- Shelke (3-035R): When your opponent is dealt damage, activate Shelke.
-- 《氷》《氷》《2》《ダル》: Choose 1 Forward. Dull it.
return {
    on_opponent_receive_damage = function(ctx)
        ctx:source():activate()
    end,
    activated = {
        cp_cost = { "Ice", "Ice", "any", "any" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:dull() end
        end,
    },
}

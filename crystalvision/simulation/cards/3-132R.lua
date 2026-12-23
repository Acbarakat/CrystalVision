-- Quacho Queen (3-132R): 《水》《1》《ダル》: Choose 1 Forward. It gains +1000
-- power for each Forward you control until the end of the turn.
return {
    activated = {
        cp_cost = { "Water", "any" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            local forwards = ctx:count({ kind = "Forward", scope = "mine" })
            if target and forwards > 0 then target:gain_power(1000 * forwards) end
        end,
    },
}

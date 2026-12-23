-- Bard (3-007C): 《火》《火》《ダル》, put Bard into the Break Zone: All the
-- Forwards you control gain +2000 power until the end of the turn. You can
-- only use this ability during your turn.
return {
    activated = {
        cp_cost = { "Fire", "Fire" },
        dull_source = true,
        discard_source = true,
        turn_only = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine" })) do
                forward:gain_power(2000)
            end
        end,
    },
}
